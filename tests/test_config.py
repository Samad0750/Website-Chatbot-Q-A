import os

from website_rag_chatbot.config import Settings


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake_api_key")
    monkeypatch.setenv("SOURCE_URLS", "https://example.com,https://docs.example.com")
    monkeypatch.setenv("CHUNK_SIZE", "800")
    monkeypatch.setenv("CHUNK_OVERLAP", "100")
    monkeypatch.setenv("PERSIST_DIRECTORY", "test_chroma")
    monkeypatch.setenv("RETRIEVAL_K", "3")

    settings = Settings.from_env()

    assert settings.gemini_api_key == "fake_api_key"
    assert settings.urls == ("https://example.com", "https://docs.example.com")
    assert settings.chunk_size == 800
    assert settings.chunk_overlap == 100
    assert settings.persist_directory.name == "test_chroma"
    assert settings.retrieval_k == 3
