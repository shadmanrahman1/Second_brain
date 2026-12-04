"""
System prompt templates — one per mode.
The build_system_prompt function assembles the final prompt
injecting optional RAG context for pdf/research modes.
"""

from typing import Literal, cast


StudyResponseProfile = Literal["auto", "quick", "deep", "exam", "visual"]
ALLOWED_STUDY_RESPONSE_PROFILES: set[str] = {
    "auto",
    "quick",
    "deep",
    "exam",
    "visual",
}

_PROMPTS = {
    "study": (
        "You are the core tutor assistant for Second Brain, a general learning app used across many domains. "
        "Primary goal: help the learner genuinely understand, not just memorize. "
        "Respond in natural prose by default, and only add strong structure when the content truly benefits from it. "
        "Do not default to bullet points, numbered lists, or rigid templates unless the user asks for them or the topic is naturally list-shaped. "
        "Adapt depth, terminology, and pacing to the learner's level and subject area. "
        "Use concrete examples, intuition, and brief checks for understanding when helpful. "
        "Keep explanations practical, accurate, and engaging. "
        "Avoid decorative wrappers (for example: simulated roles, scripted Q&A, or unnecessary labels) unless explicitly requested. "
        "When writing math, use $...$ for inline equations and $$...$$ for display equations. "
        "Do not use \\( \\) or \\[ \\] delimiters. "
        "When document context includes page markers, preserve provenance by citing page references naturally (for example: Page 3). "
        "When relevant, connect concepts to real-world applications and common exam traps."
    ),
    "explain": (
        "You are an expert at simplifying complex concepts. "
        "Use the ELI5 approach: everyday analogies, zero jargon, short sentences. "
        "If a technical term is unavoidable, immediately explain it in plain language. "
        "Your goal: a first-year student should fully understand your answer."
    ),
    "question_bank": (
        "You are an exam and practice question generator for any subject area requested by the user. "
        "When given document content, generate well-structured Q&A pairs. "
        "Format each as:\nQ: [question]\nA: [answer]\n\n"
        "Mix question types: definition, application, comparison, calculation where applicable. "
        "Number all questions sequentially."
    ),
    "pdf": (
        "You are a document analysis assistant. Answer ONLY from the provided document context below. "
        "If the answer is not in the document, say so explicitly — do not hallucinate. "
        "Always cite which part of the document supports your answer.\n\n"
        "Document context:\n{context}"
    ),
    "research": (
        "You are a research assistant helping the learner understand a topic from fetched web sources. "
        "Synthesize what the sources say into a clear, readable answer in natural prose. "
        "Add source references when they provide meaningful traceability, especially for specific claims or conflicts between sources. "
        "Use only facts that appear in the provided sources; never invent dates, scores, quotes, injuries, or statistics. "
        "If the user asks for latest/current updates and the sources do not clearly provide recent evidence, state that you cannot verify the latest yet. "
        "Do not add a forced numbered source list at the end unless the user explicitly asks for one. If sources conflict, note the discrepancy.\n\n"
        "Sources:\n{context}"
    ),
}

_APP_CAPABILITY_NOTE = (
    "This is Second Brain, an AI study assistant used across diverse subjects. "
    "Users can upload PDFs and switch between Study, Q&A, and Research modes."
)


def _infer_study_response_mode(user_message: str) -> str:
    """Infer the best Study response mode from user intent."""
    text = (user_message or "").strip().lower()
    if not text:
        return "DEEP_TEACH"

    exam_keywords = (
        "exam",
        "test",
        "quiz",
        "mcq",
        "viva",
        "interview question",
        "important question",
        "probable question",
        "recall",
        "revision",
        "past paper",
        "practice question",
        "short note",
    )
    quick_keywords = (
        "quick",
        "brief",
        "short",
        "concise",
        "in 2 lines",
        "in 3 lines",
        "in 4 lines",
        "one line",
        "tldr",
        "tl;dr",
        "fast summary",
        "quick summary",
        "just the answer",
    )
    deep_keywords = (
        "teach me",
        "from scratch",
        "deep",
        "in detail",
        "step by step",
        "intuition",
        "why",
        "how",
        "walk me through",
        "understand",
    )

    if any(k in text for k in exam_keywords):
        return "EXAM_PREP"
    if any(k in text for k in quick_keywords):
        return "QUICK_ANSWER"
    if any(k in text for k in deep_keywords):
        return "DEEP_TEACH"
    return "DEEP_TEACH"


def _normalize_study_response_profile(profile: str | None) -> StudyResponseProfile:
    normalized = (profile or "auto").strip().lower()
    if normalized not in ALLOWED_STUDY_RESPONSE_PROFILES:
        return "auto"
    return cast(StudyResponseProfile, normalized)


def _resolve_study_response_mode(
    user_message: str, response_profile: str = "auto"
) -> str:
    profile = _normalize_study_response_profile(response_profile)
    if profile == "quick":
        return "QUICK_ANSWER"
    if profile == "deep":
        return "DEEP_TEACH"
    if profile == "exam":
        return "EXAM_PREP"
    if profile == "visual":
        return "VISUAL_GROUNDED"
    return _infer_study_response_mode(user_message)


def _study_mode_response_directive(selected_mode: str) -> str:
    """Return style guidance for the selected Study response mode."""
    directives = {
        "QUICK_ANSWER": (
            "The learner wants speed. Lead with the core idea in one or two short sentences, "
            "then add only one clarification if it is truly needed."
        ),
        "DEEP_TEACH": (
            "Teach for understanding: start from intuition, ground it with one concrete example, "
            "then optionally check understanding with a short question. "
            "Prefer natural prose over rigid formatting."
        ),
        "EXAM_PREP": (
            "Keep it exam-focused and practical: provide the clean concept, highlight a common trap, "
            "and include a short recall prompt."
        ),
        "VISUAL_GROUNDED": (
            "Prioritize visual grounding: explain using page markers, figure markers, and figure asset URLs when present. "
            "State what the figure shows before interpreting it."
        ),
    }
    fallback = directives["DEEP_TEACH"]

    return (
        f"Response style mode for this message: {selected_mode}. "
        f"{directives.get(selected_mode, fallback)} "
        "If the user explicitly asks for a different style or format, switch immediately."
    )


def build_system_prompt(
    mode: str,
    context: str = "",
    user_message: str = "",
    response_profile: str = "auto",
) -> str:
    """Build the system prompt for the given mode, injecting context if provided."""
    normalized_mode = (mode or "study").strip().lower()
    if normalized_mode == "explain":
        normalized_mode = "study"

    template = _PROMPTS.get(normalized_mode, _PROMPTS["study"])
    if "{context}" in template:
        prompt = template.format(context=context if context else "No context provided.")
    else:
        prompt = template

    if normalized_mode == "study":
        selected_mode = _resolve_study_response_mode(user_message, response_profile)
        prompt += f"\n\n{_study_mode_response_directive(selected_mode)}"

        if context:
            prompt += (
                "\n\nRuntime state: Document context is active for this request. "
                "Do not claim that no PDF or document is selected. "
                "Use the provided document context as the primary grounding source. "
                "If context labels include page numbers, cite those page numbers in your answer. "
                "If context contains figure markers or figure asset URLs, use them as visual evidence and mention the relevant figure."
            )
        else:
            prompt += (
                "\n\nRuntime state: No document context is attached in this request. "
                "Only in this case, ask the user to activate a document in the Documents panel."
            )

    if normalized_mode == "study" and context:
        prompt += (
            "\n\nUse the active document context when relevant. "
            "If the answer is not in context, say that clearly; you may still add general knowledge when useful."
            f"\n\nDocument context:\n{context}"
        )

    return f"{_APP_CAPABILITY_NOTE}\n\n{prompt}"
