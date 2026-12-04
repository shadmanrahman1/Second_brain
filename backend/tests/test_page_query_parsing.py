from app.chat.router import _extract_requested_page_number, _looks_like_figure_query


def test_extract_requested_page_number_numeric_form():
    assert _extract_requested_page_number("What is on page 1?") == 1
    assert _extract_requested_page_number("Summarize page 12") == 12


def test_extract_requested_page_number_ordinal_form():
    assert _extract_requested_page_number("Explain the 3rd page") == 3
    assert _extract_requested_page_number("What is in first page?") == 1
    assert _extract_requested_page_number("Give key ideas from page second") == 2


def test_extract_requested_page_number_absent():
    assert _extract_requested_page_number("Summarize the PDF") is None
    assert _extract_requested_page_number("") is None


def test_looks_like_figure_query_detection():
    assert _looks_like_figure_query("Explain the diagram on page 4") is True
    assert _looks_like_figure_query("What does the ECG waveform show?") is True
    assert _looks_like_figure_query("Summarize chapter one") is False
