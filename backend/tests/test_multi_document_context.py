import asyncio

import numpy as np

import app.pdf.service as pdf_service


def test_get_rag_context_for_documents_uses_all_unique_document_ids(monkeypatch):
    monkeypatch.setattr(pdf_service, "_selected_backend", lambda: "astra")
    monkeypatch.setattr(
        pdf_service,
        "_embed_texts",
        lambda texts: np.array([[0.1, 0.2, 0.3]], dtype="float32"),
    )

    called_ids: list[str] = []

    def fake_search_rows(
        document_id: str,
        query_vec: list[float],
        k: int,
        page_number: int | None = None,
        figure_only: bool = False,
    ) -> list[dict]:
        called_ids.append(document_id)
        return [{"text": f"{document_id}-chunk", "chunk_index": 0, "page_number": 1}]

    monkeypatch.setattr(pdf_service, "_search_astra_rows", fake_search_rows)

    context = asyncio.run(
        pdf_service.get_rag_context_for_documents(
            ["doc-a", "doc-b", "doc-a", "doc-c"],
            "force plate biomechanics",
            k=8,
        )
    )

    assert called_ids == ["doc-a", "doc-b", "doc-c"]
    assert "doc-a-chunk" in context
    assert "doc-b-chunk" in context
    assert "doc-c-chunk" in context


def test_get_rag_context_for_documents_uses_figure_only_filter(monkeypatch):
    monkeypatch.setattr(pdf_service, "_selected_backend", lambda: "astra")
    monkeypatch.setattr(
        pdf_service,
        "_embed_texts",
        lambda texts: np.array([[0.1, 0.2, 0.3]], dtype="float32"),
    )

    figure_flags: list[bool] = []

    def fake_search_rows(
        document_id: str,
        query_vec: list[float],
        k: int,
        page_number: int | None = None,
        figure_only: bool = False,
    ) -> list[dict]:
        figure_flags.append(figure_only)
        return [
            {
                "text": f"{document_id}-figure-caption",
                "chunk_index": 3,
                "page_number": 2,
                "is_figure": True,
            }
        ]

    monkeypatch.setattr(pdf_service, "_search_astra_rows", fake_search_rows)

    context = asyncio.run(
        pdf_service.get_rag_context_for_documents(
            ["doc-a", "doc-b"],
            "Explain the graph",
            k=6,
            figure_only=True,
        )
    )

    assert figure_flags == [True, True]
    assert "Figure" in context
