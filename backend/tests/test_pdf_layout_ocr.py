import app.pdf.service as pdf_service


class _FakeTable:
    def __init__(self) -> None:
        self.bbox = (10.0, 60.0, 200.0, 120.0)

    def extract(self):
        return [["Concept", "Definition"], ["Momentum", "Mass x velocity"]]


class _FakeTableFinder:
    def __init__(self, tables):
        self.tables = tables


class _FakeLayoutPage:
    def get_text(self, mode=None):
        if mode == "blocks":
            return [
                (0.0, 120.0, 100.0, 150.0, "Bottom paragraph", 1, 0),
                (0.0, 20.0, 100.0, 50.0, "Top heading", 0, 0),
            ]
        return "fallback text"

    def find_tables(self):
        return _FakeTableFinder([_FakeTable()])


class _FakeSparsePage:
    def get_text(self, mode=None):
        if mode == "blocks":
            return [(0.0, 10.0, 80.0, 20.0, "x", 0, 0)]
        return "x"

    def find_tables(self):
        return _FakeTableFinder([])


class _FakeDoc:
    def __init__(self, pages):
        self._pages = pages
        self.page_count = len(pages)

    def __iter__(self):
        return iter(self._pages)

    def close(self):
        return None


class _FakeRect:
    def __init__(self, width: float, height: float) -> None:
        self.width = width
        self.height = height


class _FakeFigurePage:
    def __init__(self) -> None:
        self.rect = _FakeRect(1000.0, 1000.0)

    def get_text(self, mode=None):
        if mode == "dict":
            return {
                "blocks": [
                    {"type": 1, "bbox": [100.0, 150.0, 500.0, 550.0]},
                    {"type": 1, "bbox": [5.0, 5.0, 15.0, 15.0]},
                    {"type": 0, "bbox": [0.0, 0.0, 10.0, 10.0]},
                ]
            }
        return ""


def test_extract_page_layout_text_orders_blocks_and_tables(monkeypatch):
    monkeypatch.setattr(pdf_service.settings, "pdf_extract_tables", True)

    text = pdf_service._extract_page_layout_text(_FakeLayoutPage())

    top_idx = text.find("Top heading")
    table_idx = text.find("[TABLE 1]")
    bottom_idx = text.find("Bottom paragraph")

    assert top_idx != -1
    assert table_idx != -1
    assert bottom_idx != -1
    assert top_idx < table_idx < bottom_idx


def test_build_page_aware_chunks_adds_ocr_for_sparse_pages(monkeypatch):
    fake_doc = _FakeDoc([_FakeSparsePage()])

    monkeypatch.setattr(pdf_service.fitz, "open", lambda stream, filetype: fake_doc)
    monkeypatch.setattr(pdf_service.settings, "pdf_chunk_size", 1200)
    monkeypatch.setattr(pdf_service.settings, "pdf_chunk_overlap", 0)
    monkeypatch.setattr(pdf_service.settings, "pdf_extract_tables", False)
    monkeypatch.setattr(pdf_service.settings, "pdf_enable_ocr_fallback", True)
    monkeypatch.setattr(pdf_service.settings, "pdf_ocr_min_chars_per_page", 20)
    monkeypatch.setattr(pdf_service.settings, "pdf_ocr_max_pages_per_document", 2)
    monkeypatch.setattr(pdf_service.settings, "openrouter_api_key", "test-key")
    monkeypatch.setattr(
        pdf_service,
        "_ocr_page_with_openrouter",
        lambda page, page_number: "OCR recovered text",
    )

    records, page_count = pdf_service._build_page_aware_chunks(b"%PDF")

    assert page_count == 1
    assert len(records) == 1
    assert records[0]["page_number"] == 1
    assert records[0]["source"] == "layout+ocr"
    assert "OCR Fallback" in records[0]["text"]


def test_build_page_aware_chunks_skips_ocr_when_disabled(monkeypatch):
    fake_doc = _FakeDoc([_FakeSparsePage()])
    call_count = {"count": 0}

    def _fake_ocr(page, page_number):
        call_count["count"] += 1
        return "OCR text"

    monkeypatch.setattr(pdf_service.fitz, "open", lambda stream, filetype: fake_doc)
    monkeypatch.setattr(pdf_service.settings, "pdf_chunk_size", 1200)
    monkeypatch.setattr(pdf_service.settings, "pdf_chunk_overlap", 0)
    monkeypatch.setattr(pdf_service.settings, "pdf_extract_tables", False)
    monkeypatch.setattr(pdf_service.settings, "pdf_enable_ocr_fallback", False)
    monkeypatch.setattr(pdf_service.settings, "pdf_ocr_min_chars_per_page", 20)
    monkeypatch.setattr(pdf_service, "_ocr_page_with_openrouter", _fake_ocr)

    records, _ = pdf_service._build_page_aware_chunks(b"%PDF")

    assert len(records) == 1
    assert records[0]["source"] == "layout"
    assert call_count["count"] == 0


def test_extract_figure_blocks_filters_small_regions(monkeypatch):
    monkeypatch.setattr(pdf_service.settings, "pdf_figure_min_block_area_ratio", 0.01)

    figures = pdf_service._extract_figure_blocks(_FakeFigurePage())

    assert len(figures) == 1
    assert figures[0]["bbox_xyxy"] == [100.0, 150.0, 500.0, 550.0]
    assert figures[0]["bbox_xywh"] == [100.0, 150.0, 400.0, 400.0]


def test_resolve_processing_controls_text_profile_disables_expensive_paths(monkeypatch):
    monkeypatch.setattr(pdf_service.settings, "pdf_enable_ocr_fallback", True)
    monkeypatch.setattr(pdf_service.settings, "pdf_enable_figure_indexing", True)
    monkeypatch.setattr(pdf_service.settings, "pdf_max_figures_per_document", 12)

    controls = pdf_service._resolve_processing_controls("text")

    assert controls["profile"] == "text"
    assert controls["ocr_enabled"] is False
    assert controls["ocr_max_pages_per_document"] == 0
    assert controls["figure_index_enabled"] is False
    assert controls["max_figures_per_document"] == 0


def test_resolve_processing_controls_scanned_profile_forces_capped_ocr(monkeypatch):
    monkeypatch.setattr(pdf_service.settings, "pdf_enable_ocr_fallback", False)
    monkeypatch.setattr(pdf_service.settings, "pdf_ocr_max_pages_per_document", 4)

    controls = pdf_service._resolve_processing_controls("scanned")

    assert controls["profile"] == "scanned"
    assert controls["ocr_enabled"] is True
    assert controls["ocr_min_chars_per_page"] == 10000
    assert controls["ocr_max_pages_per_document"] == 8
