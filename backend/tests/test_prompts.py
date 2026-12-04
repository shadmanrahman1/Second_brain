from app.chat.prompts import build_system_prompt


def test_build_system_prompt_defaults_to_study_mode_for_unknown_mode():
    prompt = build_system_prompt("unknown-mode")
    assert "core tutor assistant" in prompt
    assert "Second Brain" in prompt


def test_pdf_prompt_injects_context_when_provided():
    context = "Section 2: Ohm's law in tissue models"
    prompt = build_system_prompt("pdf", context=context)
    assert context in prompt
    assert "Answer ONLY from the provided document context" in prompt


def test_pdf_prompt_uses_fallback_context_when_missing():
    prompt = build_system_prompt("pdf", context="")
    assert "No context provided." in prompt


def test_study_prompt_selects_quick_answer_mode_from_user_intent():
    prompt = build_system_prompt(
        "study",
        user_message="Give me a quick 3-line summary of osmosis.",
    )
    assert "Response style mode for this message: QUICK_ANSWER." in prompt


def test_study_prompt_selects_exam_prep_mode_from_user_intent():
    prompt = build_system_prompt(
        "study",
        user_message="I have an exam tomorrow. Give me traps and recall questions on osmosis.",
    )
    assert "Response style mode for this message: EXAM_PREP." in prompt


def test_study_prompt_defaults_to_deep_teach_mode_when_not_quick_or_exam():
    prompt = build_system_prompt(
        "study",
        user_message="Teach me osmosis from scratch with intuition.",
    )
    assert "Response style mode for this message: DEEP_TEACH." in prompt


def test_study_prompt_honors_explicit_response_profile_override():
    prompt = build_system_prompt(
        "study",
        user_message="Teach me osmosis from scratch with intuition.",
        response_profile="quick",
    )
    assert "Response style mode for this message: QUICK_ANSWER." in prompt


def test_study_prompt_supports_visual_grounded_profile():
    prompt = build_system_prompt(
        "study",
        context="[Figure] Page 2\n[Figure Asset URL]\nhttps://example.com/fig.png",
        user_message="Explain this figure",
        response_profile="visual",
    )
    assert "Response style mode for this message: VISUAL_GROUNDED." in prompt
