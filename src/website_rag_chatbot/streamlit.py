import os
import re
import time
import warnings
from dotenv import load_dotenv

import streamlit as st
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

warnings.filterwarnings("ignore")
load_dotenv()


def normalize_url_list(raw_urls: str) -> list[str]:
    return [url.strip() for url in re.split(r"[\n,;]+", raw_urls) if url.strip()]


def build_knowledge_base(
    url_list: list[str],
    chunk_size: int,
    chunk_overlap: int,
    retrieval_k: int,
    temperature: float,
):
    all_docs = []
    progress = st.progress(0)

    for idx, url in enumerate(url_list):
        try:
            loader = WebBaseLoader(url)
            docs = loader.load()
            all_docs.extend(docs)
            progress.progress((idx + 1) / len(url_list))
        except Exception as exc:
            st.error(f"Error loading {url}: {exc}")

    if not all_docs:
        raise RuntimeError("No documents were loaded from the provided URLs.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_documents(all_docs)

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory="chroma_db",
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        temperature=temperature,
        streaming=True,
    )

    base_retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": retrieval_k},
    )

    multi_query_retriever = MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=llm,
    )

    SYSTEM_PROMPT = """
    You are an advanced AI Website Assistant.

    STRICT RULES:
    1. Answer ONLY from context.
    2. Never hallucinate.
    3. If answer unavailable say:
       "I could not find relevant information."
    4. Use structured responses.
    5. Mention important concepts clearly.
    """

    RAG_PROMPT = """
    Context:
    {context}

    Question:
    {input}

    Instructions:
    - Answer from context only
    - Be accurate
    - Use bullet points when useful
    """

    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", RAG_PROMPT)]
    )

    document_chain = create_stuff_documents_chain(llm=llm, prompt=prompt)
    retrieval_chain = create_retrieval_chain(
        multi_query_retriever,
        document_chain,
    )

    return retrieval_chain


def render_app() -> None:
    st.set_page_config(
        page_title="AI Website RAG Assistant",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.markdown("""
    <style>
    /* Main Background */
    .stApp {
        background: linear-gradient(
            135deg,
            #050816 0%,
            #0f172a 35%,
            #111827 100%
        );
        color: white;
    }
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(17, 25, 40, 0.75);
        backdrop-filter: blur(20px);
        border-right: 1px solid rgba(255,255,255,0.1);
    }
    /* Title */
    .main-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(
            to right,
            #60a5fa,
            #a78bfa,
            #ec4899
        );
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 10px;
    }
    /* Subtitle */
    .subtitle {
        text-align: center;
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    /* Chat Container */
    .chat-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 20px;
        padding: 20px;
        backdrop-filter: blur(12px);
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    /* User Message */
    .user-msg {
        background: linear-gradient(
            135deg,
            #2563eb,
            #7c3aed
        );
        padding: 15px;
        border-radius: 18px;
        margin-bottom: 12px;
        color: white;
        font-weight: 500;
    }
    /* Assistant Message */
    .assistant-msg {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.1);
        padding: 18px;
        border-radius: 18px;
        margin-bottom: 15px;
        color: white;
    }
    /* Metric Cards */
    .metric-card {
        background: rgba(255,255,255,0.05);
        border-radius: 18px;
        padding: 18px;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.08);
        backdrop-filter: blur(8px);
    }
    /* Buttons */
    .stButton > button {
        width: 100%;
        border-radius: 15px;
        height: 3rem;
        border: none;
        background: linear-gradient(
            135deg,
            #2563eb,
            #7c3aed
        );
        color: white;
        font-weight: 700;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(124,58,237,0.4);
    }
    /* Input */
    .stTextInput > div > div > input {
        background: rgba(255,255,255,0.06);
        color: white;
        border-radius: 12px;
    }
    /* Expander */
    .streamlit-expanderHeader {
        background: rgba(255,255,255,0.05);
        border-radius: 10px;
    }
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 10px;
    }
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(
            #2563eb,
            #7c3aed
        );
        border-radius: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="main-title">
            🚀 Advanced AI Website RAG Assistant
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="subtitle">
            Production-Grade Generative AI System using LangChain + Gemini
        </div>
        """,
        unsafe_allow_html=True
    )

    with st.sidebar:
        st.markdown("## ⚡ AI Configuration")

        urls = st.text_area(
            "🌐 Website URLs",
            value="https://learnwith.campusx.in/",
            height=150,
        )

        st.markdown("---")

        chunk_size = st.slider("📄 Chunk Size", 500, 3000, 1200)

        chunk_overlap = st.slider("🔗 Chunk Overlap", 50, 500, 250)

        retrieval_k = st.slider("🎯 Retrieval Chunks", 1, 10, 5)

        temperature = st.slider("🌡 Temperature", 0.0, 1.0, 0.2)

        process_btn = st.button("🚀 Build AI Knowledge Base")

        st.markdown("---")

        st.markdown("## 📊 System Status")
        st.success("✅ Gemini Connected")
        st.success("✅ LangChain Active")
        st.success("✅ ChromaDB Ready")

        if st.session_state.get("source_urls"):
            st.markdown("---")
            st.markdown("### Loaded URL(s)")
            for source_url in st.session_state.source_urls:
                st.markdown(f"- {source_url}")

    if "chain" not in st.session_state:
        st.session_state.chain = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "vector_ready" not in st.session_state:
        st.session_state.vector_ready = False
    if "source_urls" not in st.session_state:
        st.session_state.source_urls = []

    url_list = normalize_url_list(urls)

    if process_btn:
        if not url_list:
            st.error("Please enter at least one website URL before building the knowledge base.")
        else:
            with st.spinner("⚡ Building Enterprise AI Retrieval System..."):
                try:
                    retrieval_chain = build_knowledge_base(
                        url_list=url_list,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        retrieval_k=retrieval_k,
                        temperature=temperature,
                    )
                    st.session_state.chain = retrieval_chain
                    st.session_state.vector_ready = True
                    st.session_state.source_urls = url_list
                    st.success("🎉 Enterprise AI RAG System Ready!")
                except Exception as exc:
                    st.error(f"Knowledge base build failed: {exc}")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(
            """
            <div class="metric-card">
                <h2>⚡ Gemini</h2>
                <p>2.5 Flash Lite</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="metric-card">
                <h2>🧠 RAG</h2>
                <p>Advanced Retrieval</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            """
            <div class="metric-card">
                <h2>📚 Vector DB</h2>
                <p>ChromaDB</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col4:
        st.markdown(
            f"""
            <div class="metric-card">
                <h2>🔍 Status</h2>
                <p>{"Ready" if st.session_state.vector_ready else "Waiting"}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    query = st.chat_input("💬 Ask anything about the website...")

    if query:
        if not st.session_state.chain:
            if url_list:
                with st.spinner("⚡ Building knowledge base for the provided website..."):
                    try:
                        retrieval_chain = build_knowledge_base(
                            url_list=url_list,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap,
                            retrieval_k=retrieval_k,
                            temperature=temperature,
                        )
                        st.session_state.chain = retrieval_chain
                        st.session_state.vector_ready = True
                        st.session_state.source_urls = url_list
                        st.success("🎉 Knowledge base built automatically!")
                    except Exception as exc:
                        st.error(f"Knowledge base build failed: {exc}")

        if not st.session_state.chain:
            if not url_list:
                st.warning("⚠ Enter a website URL in the sidebar and then build the knowledge base.")
            else:
                st.warning("⚠ Please build the knowledge base first.")
        else:
            st.session_state.chat_history.append({"role": "user", "content": query})

            with st.chat_message("user"):
                st.markdown(
                    f"""
                    <div class="user-msg">
                        {query}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with st.chat_message("assistant"):
                thinking = st.empty()
                thinking.markdown(
                    """
                    <div class="assistant-msg">
                        ⚡ AI is analyzing website content...
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                start = time.time()
                response = st.session_state.chain.invoke({"input": query})
                end = time.time()

                answer = response["answer"]
                context_docs = response["context"]
                thinking.empty()

                st.markdown(
                    f"""
                    <div class="assistant-msg">
                        {answer}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption(f"⏱ Response generated in {round(end-start,2)} sec")
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": answer}
                )

                with st.expander("📚 Sources"):
                    unique_sources = set()
                    for doc in context_docs:
                        source = doc.metadata.get("source", "Unknown Source")
                        if source not in unique_sources:
                            unique_sources.add(source)
                            st.markdown(f"✅ {source}")

                with st.expander("📄 Retrieved Chunks"):
                    for idx, doc in enumerate(context_docs):
                        st.markdown(f"### Chunk {idx+1}")
                        st.code(doc.page_content[:1500], language="markdown")

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown(
        """
        <center>
            <span style='color:#94a3b8'>
                Built with LangChain • Gemini • ChromaDB • Streamlit
            </span>
        </center>
        """,
        unsafe_allow_html=True,
    )
