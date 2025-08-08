# --------------------------- 
# Imports
# ---------------------------
import streamlit as st
from langchain_community.document_loaders import WebBaseLoader, SeleniumURLLoader
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_huggingface import HuggingFacePipeline, HuggingFaceEmbeddings
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END
from typing import TypedDict
import torch, os, pickle, time, requests, shutil
import contextlib
import io
from sentence_transformers import CrossEncoder
import numpy as np
from tqdm import tqdm

# ---------------------------
# LangGraph Typing
# ---------------------------
class GraphState(TypedDict):
    query: str
    result: str

# ---------------------------
# Streamlit Page Settings + Styling
# ---------------------------
st.set_page_config(
    page_title="LMKR Assist",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.markdown("""<style>
    body { background-color: #011627; color: #f5f5f5; }
    .stApp { background-color: #011627; font-family: 'Segoe UI', sans-serif; }
    .stChatMessage {
        border-radius: 12px;
        padding: 12px;
        margin-bottom: 12px;
    }
    .stChatMessage[data-testid="stChatMessageUser"] {
        background-color: #011627;
        border: 2px solid #00e5e5;
        box-shadow: 0 2px 4px rgba(0, 229, 229, 0.2);
    }
    .stChatMessage[data-testid="stChatMessageAssistant"] {
        background-color: #022C43;
        border: 2px solid #00e5e5;
        box-shadow: 0 2px 4px rgba(0, 229, 229, 0.2);
    }
    .stChatMessage .stMarkdown p, 
    .stChatMessage .stMarkdown ol, 
    .stChatMessage .stMarkdown ul,
    .stChatMessage .stMarkdown li {
        color: white !important;
        font-weight: bold !important;
    }
    .stTextInput>div>input {
        background-color: #033649;
        color: white !important;
        font-weight: bold;
        border: 1px solid #00e5e5;
    }
    .stButton>button {
        background-color: #00e5e5 !important;
        color: black !important;
        border-radius: 20px;
        padding: 10px 20px;
        font-weight: bold;
        border: none;
    }
    .stChatMessageAvatar {
        display: none !important;
    }
    .stChatMessage .stChatMessageIcon {
        display: none !important;
    }
    .stChatInput .stTextInput textarea::placeholder {
        color: #aaaaaa !important;
        font-weight: normal !important;
    }
    .stChatInput .stTextInput textarea {
        color: white !important;
        font-weight: bold !important;
        background-color: #033649;
        border: 1px solid #00e5e5;
    }
    @keyframes fadeIn {
        from { opacity: 0.8; transform: translateY(4px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .stChatMessage {
        animation: fadeIn 0.2s ease-out;
    }
    /* Customize feedback buttons */
    .stButton>button[kind="primary"] {
        background-color: #00e5e5 !important;
        color: #011627 !important;
        font-weight: bold;
        border: none;
    }
    .stButton>button[kind="secondary"] {
        background-color: #033649 !important;
        color: #00e5e5 !important;
        font-weight: bold;
        border: 1px solid #00e5e5;
    }
    .stButton>button:hover {
        opacity: 0.9;
        transform: scale(0.98);
        transition: all 0.2s ease;
    }
</style>""", unsafe_allow_html=True)

# ---------------------------
# Session State Setup
# ---------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I'm LMKR Assist. How can I help you today?"}
    ]

if "unsafe_attempts" not in st.session_state:
    st.session_state.unsafe_attempts = 0

if "feedback_data" not in st.session_state:
    st.session_state.feedback_data = {
        "queries": [],
        "documents": [],
        "labels": [],
        "response_times": []
    }

# ---------------------------
# Advanced Retrieval Components
# ---------------------------
@st.cache_resource
def load_cross_encoder():
    return CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

def augment_query_generated(query):
    """Generate hypothetical answer for query expansion"""
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant. Generate a hypothetical answer to help with document retrieval."
        },
        {"role": "user", "content": query}
    ]
    
    # Using the existing LLM instead of OpenAI for consistency
    prompt = f"Generate a hypothetical answer to: {query}"
    llm = load_llm()
    response = llm.invoke(prompt)
    return response

def augment_multiple_query(query):
    """Generate related questions for query expansion"""
    messages = [
        {
            "role": "system",
            "content": "Suggest up to three additional related questions to help find information. "
                       "Suggest only short questions without compound sentences."
        },
        {"role": "user", "content": query}
    ]
    
    # Using the existing LLM
    prompt = f"Generate 3 related questions for: {query}"
    llm = load_llm()
    response = llm.invoke(prompt)
    return [query] + [q.strip() for q in response.split("\n") if q.strip()]

def rerank_documents(query, documents, cross_encoder):
    """Re-rank documents using cross-encoder"""
    if not documents:
        return documents
        
    pairs = [[query, doc.page_content if hasattr(doc, 'page_content') else doc] for doc in documents]
    scores = cross_encoder.predict(pairs)
    ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, score in ranked]

# ---------------------------
# Moderation and Core Components
# ---------------------------
TOGETHER_API_KEY = "f8a2f104388dd230e29642cc731112ed895327ae90802a79402d89fc3f653c4a"

def detect_inappropriate_content(input_text):
    """Detect inappropriate content using Together API"""
    url = "https://api.together.xyz/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {TOGETHER_API_KEY}",
        "Content-Type": "application/json"
    }
    
    prompt = f"""Analyze this message for inappropriate content. Respond only with 'yes' or 'no'.
    Message: "{input_text}" """
    
    data = {
        "model": "meta-llama/Llama-3-8b-chat-hf",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 10
    }

    try:
        response = requests.post(url, json=data, headers=headers, timeout=10)
        response.raise_for_status()
        output = response.json()
        decision = output["choices"][0]["message"]["content"].strip().lower()
        return "yes" in decision
    except Exception as e:
        print(f"Moderation API error: {e}")
        danger_words = ["kill myself", "suicide", "hurt myself", "want to die"]
        return any(word in input_text.lower() for word in danger_words)

# ---------------------------
# Cached Static Docs
# ---------------------------
STATIC_URLS = [
    "https://lmkr.com/home/company/",
    "https://lmkr.com/services-expertise/",
    "https://lmkr.com/contact/"
]
DYNAMIC_URLS = [
    "https://lmkr.com/",
    "https://lmkr.com/announcements/",
    "https://lmkr.com/careers/"
]
STATIC_CACHE = "cached_static_docs.pkl"
DYNAMIC_CACHE = "cached_dynamic_docs.pkl"
FAISS_CACHE = "cached_vector_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

@st.cache_data
def load_static_docs():
    if os.path.exists(STATIC_CACHE):
        with open(STATIC_CACHE, "rb") as f:
            return pickle.load(f)
    docs = WebBaseLoader(STATIC_URLS).load()
    with open(STATIC_CACHE, "wb") as f:
        pickle.dump(docs, f)
    return docs

def refresh_dynamic_docs():
    dynamic_loader = SeleniumURLLoader(urls=DYNAMIC_URLS)
    docs = dynamic_loader.load()
    with open(DYNAMIC_CACHE, "wb") as f:
        pickle.dump(docs, f)
    return docs

@st.cache_data
def load_dynamic_docs():
    if os.path.exists(DYNAMIC_CACHE):
        with open(DYNAMIC_CACHE, "rb") as f:
            return pickle.load(f)
    return refresh_dynamic_docs()

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

@st.cache_resource
def get_vector_db():
    embeddings = load_embeddings()
    if os.path.exists(FAISS_CACHE):
        return FAISS.load_local(FAISS_CACHE, embeddings, allow_dangerous_deserialization=True)
    all_docs = load_static_docs() + load_dynamic_docs()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    split_docs = splitter.split_documents(all_docs)
    for i, doc in enumerate(split_docs):
        doc.metadata["source"] = f"Chunk {i+1}"
    vector_db = FAISS.from_documents(split_docs, embeddings)
    vector_db.save_local(FAISS_CACHE)
    return vector_db

@st.cache_resource
def load_llm():
    model_name = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=100,
        do_sample=False,
        device=0 if torch.cuda.is_available() else -1
    )
    return HuggingFacePipeline(pipeline=pipe)

# ---------------------------
# Enhanced QA System with Advanced Retrieval
# ---------------------------
@st.cache_resource
def setup_graph():
    retriever = get_vector_db().as_retriever(search_kwargs={"k": 10})  # Retrieve more for re-ranking
    llm = load_llm()
    cross_encoder = load_cross_encoder()
    
    prompt_template = PromptTemplate.from_template(
        "Strictly use only the following context to answer the question. "
        "If the answer cannot be found in the context, respond exactly with: "
        "'I'm sorry, I don't know the answer to this question. "
        "Please connect with the relevant customer service department for this.'\n\n"
        "Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:"
    )
    
    # Career keywords
    career_keywords = [
        "job", "jobs", "openings", "hiring", "vacancy", "vacancies", 
        "career", "careers", "internship", "apply"
    ]
    
    # Contact triggers
    def is_career_query(query: str) -> bool:
        query_lower = query.lower()
        return any(keyword in query_lower for keyword in career_keywords)

    def is_general_contact_query(query: str) -> bool:
        query_lower = query.lower()
        general_phrases = [
            "how can i contact lmkr",
            "i want to contact lmkr",
            "get in touch with lmkr",
            "how do i contact lmkr",
            "reach out to lmkr",
            "contact lmkr"
        ]
        return any(phrase in query_lower for phrase in general_phrases)
    
    def route_query(state: GraphState) -> str:
        query = state["query"]
        if is_career_query(query): return "career_handler"
        if is_general_contact_query(query): return "contact_handler"
        return "qa_handler"
    
    def handle_career(state: GraphState) -> GraphState:
        return {
            "query": state["query"],
            "result": "For job openings and career opportunities, please visit our official careers page: https://lmkr.com/careers/"
        }
    
    def handle_contact(state: GraphState) -> GraphState:
        return {
            "query": state["query"],
            "result": "You can contact LMKR through their official contact page: https://lmkr.com/contact/"
        }
    
    def enhanced_retrieval(query):
        """Enhanced retrieval with query expansion and re-ranking"""
        # First try with original query
        docs = retriever.invoke(query)
        
        # If few results, try query expansion
        if len(docs) < 3:
            try:
                # Method 1: Hypothetical answer expansion
                hypothetical_answer = augment_query_generated(query)
                joint_query = f"{query} {hypothetical_answer}"
                docs += retriever.invoke(joint_query)
                
                # Method 2: Multiple query expansion
                multi_queries = augment_multiple_query(query)
                for q in multi_queries[1:]:  # Skip original query
                    docs += retriever.invoke(q)
            except Exception as e:
                print(f"Query expansion failed: {e}")
        
        # Deduplicate and re-rank
        unique_docs = list({doc.page_content: doc for doc in docs}.values())
        ranked_docs = rerank_documents(query, unique_docs, cross_encoder)
        
        return ranked_docs[:5]  # Return top 5 after re-ranking
    
    def handle_qa(state: GraphState) -> GraphState:
        try:
            # Enhanced retrieval
            retrieval_start = time.time()
            docs = enhanced_retrieval(state["query"])
            retrieval_time = time.time() - retrieval_start
            
            # Prepare context from top documents
            context = "\n\n".join([doc.page_content for doc in docs[:3]])
            
            # Generate answer
            generation_start = time.time()
            response = llm.invoke(prompt_template.format(
                context=context,
                question=state["query"]
            ))
            generation_time = time.time() - generation_start
            
            total_time = time.time() - retrieval_start
            print(f"\nResponse Time Breakdown:")
            print(f"- Retrieval: {retrieval_time:.2f}s")
            print(f"- Generation: {generation_time:.2f}s")
            print(f"- Total: {total_time:.2f}s")
            
            # Store feedback data
            st.session_state.feedback_data["queries"].append(state["query"])
            st.session_state.feedback_data["documents"].append(docs)
            st.session_state.feedback_data["response_times"].append(total_time)
            
            return {
                "query": state["query"],
                "result": response.strip()
            }
        except Exception as e:
            print(f"Error processing query: {e}")
            return {
                "query": state["query"],
                "result": "I'm having trouble answering that. Could you please rephrase your question?"
            }
    
    builder = StateGraph(GraphState)
    builder.set_conditional_entry_point(route_query)
    builder.add_node("career_handler", handle_career)
    builder.add_node("contact_handler", handle_contact)
    builder.add_node("qa_handler", handle_qa)
    builder.add_edge("career_handler", END)
    builder.add_edge("contact_handler", END)
    builder.add_edge("qa_handler", END)
    return builder.compile()

# ---------------------------
# UI - Load Backend
# ---------------------------
with st.spinner("Setting up assistant..."):
    with contextlib.redirect_stdout(io.StringIO()):
        graph = setup_graph()

# ---------------------------
# Streamlit UI
# ---------------------------
col1, col2 = st.columns([1, 6])
with col1: st.image("lmkr_logo.jpeg", width=70)
with col2:
    st.markdown("<h1 style='color:#00e5e5; margin-bottom: 0;'>LMKR Assist Chatbot</h1>", unsafe_allow_html=True)
st.markdown("<p style='color: #cccccc;'>Ask me anything about LMKR – from services and expertise to careers and contact info.</p>", unsafe_allow_html=True)

# Move the refresh button above the chat interface
if st.button("🔄 Refresh Latest LMKR Data"):
    with st.spinner("Fetching fresh dynamic data..."):
        refresh_dynamic_docs()
        try:
            if os.path.exists(FAISS_CACHE):
                shutil.rmtree(FAISS_CACHE)
            st.success("Dynamic data refreshed! Please reload the app to apply changes.")
        except Exception as e:
            st.error(f"Could not clear FAISS cache: {e}")

st.markdown("""<hr style='border: 1px solid #00e5e5;'>""", unsafe_allow_html=True)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Your message")
if user_input:
    try:
        is_inappropriate = detect_inappropriate_content(user_input)
    except Exception as e:
        print(f"Moderation check failed: {e}")
        is_inappropriate = False

    if is_inappropriate:
        st.session_state.unsafe_attempts += 1
        if st.session_state.unsafe_attempts >= 3:
            warning_msg = "⚠️ **Multiple inappropriate messages detected** - This conversation will be ended."
        else:
            warning_msg = "🚫 **Inappropriate message detected** - Please rephrase your question."
        st.session_state.messages.append({"role": "assistant", "content": warning_msg})
        with st.chat_message("assistant"):
            st.markdown(warning_msg)
    else:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"): st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Start timing the full response
                    start_time = time.time()
                    
                    result = graph.invoke({"query": user_input})
                    answer = result["result"]
                    
                    # Calculate and print total response time
                    elapsed_time = time.time() - start_time
                    print(f"\nTotal response time: {elapsed_time:.2f} seconds")
                    
                except Exception as e:
                    print(f"Error processing query: {e}")
                    answer = "I'm having trouble answering that. Could you please rephrase your question?"
                    elapsed_time = 0
                
                # Add feedback buttons with theme colors and no emojis
                col1, col2 = st.columns([1, 1])
                with col1:
                    if st.button("Helpful", 
                               use_container_width=True,
                               help="Click if this response was helpful",
                               type="primary"):
                        st.session_state.feedback_data["labels"].append(1)
                        st.toast("Thanks for your feedback!")
                with col2:
                    if st.button("Not Helpful", 
                               use_container_width=True,
                               help="Click if this response wasn't helpful",
                               type="secondary"):
                        st.session_state.feedback_data["labels"].append(0)
                        st.toast("We'll use this feedback to improve!")
                
                st.session_state.messages.append({"role": "assistant", "content": answer})
                st.markdown(answer)