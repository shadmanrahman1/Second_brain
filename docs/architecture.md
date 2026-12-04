# Architecture

The React and Vite client in `frontend/` communicates with the FastAPI service in `backend/app/`. The client manages project and chat navigation, document upload, streamed responses, source previews, artifacts, and settings. In local workspace mode, the FastAPI service owns persistence and retrieval.

| Area | Implementation |
| --- | --- |
| Application entry point and API routes | `backend/app/main.py` and feature-specific `router.py` modules |
| Local persistence | `backend/app/storage/sqlite_store.py` uses SQLite with FTS5 |
| PDF ingestion | `backend/app/pdf/ingestion.py` stores uploaded versions, tracks ingestion jobs, and indexes their extracted content |
| PDF rendering and citations | `backend/app/pdf/reader.py` and `backend/app/pdf/router.py` render and serve pages and source crops |
| Retrieval | `backend/app/pdf/retrieval.py` combines document structure and lexical retrieval with dense retrieval when available |
| Agent runtime | `backend/app/chat/agent.py` runs model and tool calls and emits server-sent events. Providers are selected in `backend/app/router/`. |
| Tool registry and optional worker | `backend/app/tools/` exposes in-process tools. `backend/app/opencode_worker/` optionally invokes the OpenCode CLI. |
| Evaluation harness | `backend/app/eval/` builds a synthetic corpus and measures ingestion and retrieval behavior. |
| Persistent memory and artifacts | `backend/app/project_memory/`, `backend/app/memories/`, and `backend/app/artifacts/` |
| Skill definitions | `skills/`, loaded by the backend skill registry |

## Document lifecycle

An upload creates a document and queues an ingestion job. Processing extracts text and layout and can apply OCR to scanned pages. The local library stores originals and derivative files. SQLite holds document metadata, text chunks, and retrieval metadata. When dense indexing is enabled, the service adds embeddings to its configured vector store. The client queries the API for ingestion status and opens source pages and crops from citations.

## Agent harness

1. The chat request carries the active project, selected documents, and privacy settings.
2. The backend resolves the effective privacy mode and retrieves relevant document evidence. Keyless and local-only grounded requests use the in-process reader.
3. In provider-backed modes, the agent can select a model and call registered tools within its step budget. The optional OpenCode worker handles supported document tasks in a temporary workspace with a timeout.
4. The API streams the answer and its evidence as server-sent events. Citations refer to source pages the client can open.

Configured integrations can also provide embeddings, OCR, and web search. See [configuration](configuration.md) for details.

Appwrite-backed functionality and the local workspace share the API. For the supported deployment boundary and data locations, see the [security policy](../SECURITY.md) and [configuration guide](configuration.md).
