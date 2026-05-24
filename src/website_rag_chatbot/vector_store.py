from pathlib import Path
from typing import List

from langchain_chroma import Chroma
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_core.documents import Document


def create_vector_store(
    documents: List[Document], embedding_model, persist_directory: Path
) -> Chroma:
    persist_directory.mkdir(parents=True, exist_ok=True)
    return Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        persist_directory=str(persist_directory),
    )


def build_retriever(vectorstore: Chroma, llm, k: int) -> MultiQueryRetriever:
    base_retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )

    return MultiQueryRetriever.from_llm(retriever=base_retriever, llm=llm)
