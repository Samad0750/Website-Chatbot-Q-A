from typing import List

from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document


def load_documents(urls: List[str]) -> List[Document]:
    documents: List[Document] = []

    for url in urls:
        try:
            loader = WebBaseLoader(url)
            docs = loader.load()
            documents.extend(docs)
            print(f"Loaded: {url}")
        except Exception as exc:
            print(f"Failed to load {url}: {exc}")

    if not documents:
        raise RuntimeError("No documents were loaded from the configured URLs.")

    return documents
