from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    urls: tuple[str, ...]
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    llm_model: str
    persist_directory: Path
    retrieval_k: int

    @classmethod
    def from_env(cls) -> "Settings":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError("GEMINI_API_KEY must be defined in .env or environment")

        raw_urls = os.getenv("SOURCE_URLS", "https://learnwith.campusx.in/")
        urls = tuple(url.strip() for url in raw_urls.split(",") if url.strip())

        return cls(
            gemini_api_key=api_key,
            urls=urls,
            chunk_size=int(os.getenv("CHUNK_SIZE", "1200")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "250")),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2",
            ),
            llm_model=os.getenv("LLM_MODEL", "gemini-2.5-flash-lite"),
            persist_directory=Path(os.getenv("PERSIST_DIRECTORY", "chroma_db")),
            retrieval_k=int(os.getenv("RETRIEVAL_K", "5")),
        )
