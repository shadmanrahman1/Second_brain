import numpy as np

import app.pdf.service as pdf_service
from app.config import settings


def _fake_vectors(count: int) -> np.ndarray:
    return np.ones((count, settings.astra_vector_dimension), dtype="float32")


def test_openrouter_cascade_stops_on_primary_success(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(settings, "azure_openai_endpoint", "")
    monkeypatch.setattr(settings, "azure_openai_api_key", "")
    monkeypatch.setattr(settings, "embedding_provider", "openrouter")

    def openrouter_ok(texts: list[str]) -> np.ndarray:
        calls.append("openrouter")
        return _fake_vectors(len(texts))

    def local_unexpected(texts: list[str]) -> np.ndarray:
        calls.append("local")
        raise AssertionError("Local embedder should not be called when OpenRouter succeeds")

    monkeypatch.setattr(pdf_service, "_embed_texts_openrouter", openrouter_ok)
    monkeypatch.setattr(pdf_service, "_embed_texts_local", local_unexpected)

    vectors = pdf_service._embed_texts(["a", "b"])

    assert calls == ["openrouter"]
    assert vectors.shape == (2, settings.astra_vector_dimension)


def test_openrouter_cascade_falls_back_to_local_on_failure(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(settings, "azure_openai_endpoint", "")
    monkeypatch.setattr(settings, "azure_openai_api_key", "")
    monkeypatch.setattr(settings, "embedding_provider", "openrouter")

    def openrouter_fail(texts: list[str]) -> np.ndarray:
        calls.append("openrouter")
        raise RuntimeError("OpenRouter unavailable")

    def local_ok(texts: list[str]) -> np.ndarray:
        calls.append("local")
        return _fake_vectors(len(texts))

    monkeypatch.setattr(pdf_service, "_embed_texts_openrouter", openrouter_fail)
    monkeypatch.setattr(pdf_service, "_embed_texts_local", local_ok)

    vectors = pdf_service._embed_texts(["hello"])

    assert calls == ["openrouter", "local"]
    assert vectors.shape == (1, settings.astra_vector_dimension)


def test_jina_provider_falls_back_to_local_on_failure(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(settings, "azure_openai_endpoint", "")
    monkeypatch.setattr(settings, "azure_openai_api_key", "")
    monkeypatch.setattr(settings, "embedding_provider", "jina")

    def jina_fail(texts: list[str]) -> np.ndarray:
        calls.append("jina")
        raise RuntimeError("Jina unavailable")

    def local_ok(texts: list[str]) -> np.ndarray:
        calls.append("local")
        return _fake_vectors(len(texts))

    monkeypatch.setattr(pdf_service, "_embed_texts_jina", jina_fail)
    monkeypatch.setattr(pdf_service, "_embed_texts_local", local_ok)

    vectors = pdf_service._embed_texts(["x", "y", "z"])

    assert calls == ["jina", "local"]
    assert vectors.shape == (3, settings.astra_vector_dimension)
