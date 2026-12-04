from app.router.model_router import (
    GROQ_FAST_MODEL,
    OR_FALLBACK_MODEL,
    choose_model,
    get_model_catalog,
)


def test_choose_model_defaults_to_fast_groq_for_study_modes():
    provider, model = choose_model("study")
    assert provider == "groq"
    assert model == GROQ_FAST_MODEL


def test_choose_model_routes_research_to_openrouter():
    provider, model = choose_model("research")
    assert provider == "openrouter"
    assert model == OR_FALLBACK_MODEL


def test_choose_model_honors_explicit_openrouter_model_override():
    provider, model = choose_model(
        "study", requested_model="google/gemma-3-27b-it:free"
    )
    assert provider == "openrouter"
    assert model == "google/gemma-3-27b-it:free"


def test_model_catalog_contains_chat_models():
    catalog = get_model_catalog()
    assert isinstance(catalog, list)
    assert any(item.get("supports_chat") for item in catalog)
