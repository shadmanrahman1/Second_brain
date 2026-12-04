from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Appwrite (optional — local SQLite workspace works without cloud credentials)
    appwrite_endpoint: str = "https://cloud.appwrite.io/v1"
    appwrite_project_id: str = ""
    appwrite_api_key: str = ""

    # Collection / bucket IDs
    appwrite_db_id: str = "studymind"
    appwrite_chats_collection_id: str = "chats"
    appwrite_messages_collection_id: str = "messages"
    appwrite_documents_collection_id: str = "documents"
    appwrite_projects_collection_id: str = "projects"
    appwrite_pdf_bucket_id: str = "pdf-uploads"
    appwrite_document_assets_bucket_id: str = "document-assets"
    appwrite_figures_collection_id: str = "document_figures"
    appwrite_artifacts_collection_id: str = "artifacts"
    # Cost dashboard (Phase E). Auto-created on first use by app.billing.appwrite_sync.
    appwrite_cost_events_collection_id: str = "cost_events"
    appwrite_cost_budgets_collection_id: str = "cost_budgets"

    # Cost dashboard tuning. USD→BDT must be reviewed monthly — rate moves.
    # Defaults match a conservative spot rate; override via env when it drifts.
    usd_to_bdt: float = 120.0
    # Default monthly per-segment budget in BDT. User-editable in the UI;
    # these are just the seeds for a brand-new month with no row yet.
    default_budget_bdt_openrouter: float = 200.0
    default_budget_bdt_azure: float = 200.0
    # Hard ceiling = ceiling_multiplier * (openrouter + azure budget). Past
    # this, the app refuses to spend on paid models even with a confirm
    # modal. Stop-loss against Azure rate-error storms or runaway behavior.
    cost_hard_ceiling_multiplier: float = 2.0

    # Astra DB Vector (optional unless VECTOR_BACKEND=astra)
    astra_db_api_endpoint: str = ""
    astra_db_application_token: str = ""
    astra_vector_collection: str = "studymind_vectors"
    astra_vector_dimension: int = 768  # legacy: 768 (Jina), target: 3072 (Azure)
    astra_pdf_collection: str = "pdf_chunks_v2"  # Phase B: 3072-dim PDF chunks

    # Vector backend selection (qdrant = local Docker, astra = cloud legacy)
    vector_backend: str = "qdrant"  # qdrant | astra | faiss
    vector_fallback_to_faiss: bool = False

    # Qdrant — two supported modes:
    #   qdrant_path  → EMBEDDED (default). No Docker, no WSL, no separate
    #                  process. Single-process write lock; perfect for one-user
    #                  local app. Path is relative to backend/ working dir
    #                  unless absolute. When set, this WINS over qdrant_url.
    #   qdrant_url   → SERVER mode (Docker / standalone). Used only when
    #                  qdrant_path is left empty. Kept for opt-out / scale-out.
    qdrant_path: str = "qdrant_data"
    qdrant_url: str = "http://localhost:6333"
    qdrant_pdf_collection: str = "pdf_chunks_v2"

    # Azure OpenAI (Phase B — text-embedding-3-large, 3072 dims)
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_embed_deployment: str = "text-embedding-3-large"
    azure_embed_dimension: int = 3072

    # Azure Document Intelligence (Phase B — PDF OCR/layout)
    azure_docint_endpoint: str = ""
    azure_docint_key: str = ""
    # Free-tier monthly page allowance (Azure F0 SKU = 500). Resets on Azure's
    # billing-cycle boundary, which we approximate as calendar-month UTC. Used
    # by the cost dashboard to show "X / 500 free pages used".
    azure_docint_free_pages_per_month: int = 500

    # AI providers (all optional — local workspace works with zero external keys)
    groq_api_key: str = ""
    openai_api_key: str = ""
    gemini_api_key: str = ""
    openrouter_api_key: str = ""
    jina_api_key: str = ""
    tavily_api_key: str = ""

    # Optional local inference / CLI integrations
    local_llm_base_url: str = ""
    local_llm_model: str = ""
    opencode_cli_path: str = ""
    default_privacy_mode: str = "local_default"  # local_only | local_default | configured_external

    # CORS
    frontend_url: str = "http://localhost:5173"

    # Model configuration
    groq_model: str = "llama-3.3-70b-versatile"
    openrouter_model: str = "minimax/minimax-m2.5:free"
    # openrouter provider uses remote failover: openrouter -> gemini -> jina.
    embedding_provider: str = "local"  # local | openai | gemini | openrouter | jina
    embedding_model: str = "all-MiniLM-L6-v2"
    gemini_embedding_model: str = "gemini-embedding-001"
    openrouter_embedding_model: str = "google/text-embedding-004"
    jina_embedding_model: str = "jina-embeddings-v2-base-en"

    # PDF processing configuration
    pdf_chunk_size: int = 500
    pdf_chunk_overlap: int = 50
    pdf_extract_tables: bool = True
    pdf_enable_ocr_fallback: bool = False
    pdf_ocr_min_chars_per_page: int = 120
    pdf_ocr_max_pages_per_document: int = 6
    pdf_ocr_render_dpi: int = 170
    pdf_ocr_timeout_seconds: float = 90.0
    pdf_ocr_model: str = "nvidia/nemotron-nano-12b-v2-vl:free"
    pdf_enable_figure_indexing: bool = False
    pdf_max_figures_per_document: int = 12
    pdf_max_figures_per_page: int = 3
    pdf_figure_min_block_area_ratio: float = 0.005
    pdf_figure_render_dpi: int = 170
    pdf_figure_caption_model: str = "nvidia/nemotron-nano-12b-v2-vl:free"
    rag_context_k: int = 8

    # Memory configuration
    max_message_history: int = 200
    max_history_for_prompt: int = 40

    # Cross-session memory auto-extraction. When True, the agent loop runs a
    # cheap/free-model pass after each turn to silently identify user-facts
    # worth saving (preferences, role, ongoing context). Mirrors the ChatGPT
    # memory feature.
    memory_auto_extract_enabled: bool = True
    # Hard cap on how many new facts a single extraction pass may save. Stops
    # a chatty extraction from spamming the memory store with marginal facts.
    memory_auto_extract_max_facts: int = 3
    # Minimum user-message length (chars) below which extraction is skipped.
    # Short messages like "thanks" or "ok" are rarely memory-worthy.
    memory_auto_extract_min_chars: int = 15
    # Model fallback chain for extraction. We try left-to-right; a 404/429/etc.
    # on a free model falls forward to the next. All four are free-tier models —
    # no paid fallback, ever (Fix 6 from master plan v2.1).
    # Override via env: MEMORY_AUTO_EXTRACT_MODELS="model1,model2,model3"
    memory_auto_extract_models: str = (
        "google/gemma-4-31b-it:free,"
        "openai/gpt-oss-120b:free,"
        "z-ai/glm-4.5-air:free,"
        "meta-llama/llama-3.1-8b-instruct:free"
    )

    # Runtime UX/performance tuning
    emit_thinking_events: bool = True

    # Research configuration
    min_content_length: int = 400
    max_content_length: int = 6000
    tavily_max_results: int = 5
    tavily_news_days: int = 7

    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore",  # VLM_RESCUE_* and other non-Settings env vars are read directly via os.environ
    )


settings = Settings()
