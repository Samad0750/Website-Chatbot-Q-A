from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .chain import build_retrieval_chain
from .chat import chat_loop
from .config import Settings
from .embeddings import create_embedding_model
from .llm import create_llm
from .loaders import load_documents
from .prompt import build_prompt
from .vector_store import build_retriever, create_vector_store


def main() -> None:
    settings = Settings.from_env()

    print("\nLoading website content...\n")
    documents = load_documents(list(settings.urls))

    print("\nSplitting documents into chunks...\n")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Total chunks created: {len(chunks)}")

    print("\nLoading embedding model...\n")
    embedding_model = create_embedding_model(settings.embedding_model)

    print("\nCreating Chroma vector database...\n")
    vectorstore = create_vector_store(
        documents=chunks,
        embedding_model=embedding_model,
        persist_directory=settings.persist_directory,
    )
    print("Vector database created successfully!")

    print("\nInitializing Gemini model...\n")
    llm = create_llm(settings.llm_model)

    print("\nCreating advanced retriever...\n")
    multi_query_retriever = build_retriever(
        vectorstore=vectorstore,
        llm=llm,
        k=settings.retrieval_k,
    )
    print("Retriever ready!")

    prompt = build_prompt()
    retrieval_chain = build_retrieval_chain(
        multi_query_retriever,
        llm,
        prompt,
    )

    chat_loop(retrieval_chain)
