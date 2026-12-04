# Configuration

Run Uvicorn from `backend/` so it reads `backend/.env`. Vite loads its environment from the repository root. Restart the respective process after making configuration changes. For variables read directly from the process environment, such as `SECOND_BRAIN_DB_PATH`, `SECOND_BRAIN_LIBRARY_DIR`, and `BRAVE_SEARCH_BASE_URL`, export them before starting Uvicorn or add `--env-file .env` to the backend command when that file exists.

## Local data

| Path | Contents |
| --- | --- |
| `backend/data/second_brain.db` | Projects, chats, document metadata, full-text index, and project memories |
| `backend/data/library/` | Uploaded originals and processed document files |
| `backend/data/artifacts/` | Generated artifacts and metadata |
| `backend/qdrant_data/` | Default embedded Qdrant storage when that index is used |

Stop the backend before copying the local data directory and index for a backup. Keep copies of any custom paths you have configured. Use one backend process per embedded Qdrant directory.

## Optional integrations

| Feature | Configuration |
| --- | --- |
| Generative chat | Add your `OPENROUTER_API_KEY` on the backend and select an available model. |
| Local embeddings | The local upload path uses lexical indexing. For paths that compute dense embeddings, `EMBEDDING_PROVIDER=local` uses the local model when Azure embeddings are unconfigured. The model may download on first use. |
| Azure document OCR | Set `AZURE_DOCINT_ENDPOINT` and `AZURE_DOCINT_KEY` on the backend. |
| Azure embeddings | Set the Azure OpenAI endpoint, API key, and deployment. Paths that compute dense embeddings prefer Azure when its credentials are configured. Keep the embedding dimensions consistent with the index and re-index after changing the embedding model. |
| Web search | Set `TAVILY_API_KEY`. A compatible Brave search service can be configured with `BRAVE_SEARCH_BASE_URL`. |
| Appwrite | Use your own project. Configure its endpoint and project ID in both environment files, set its API key on the backend, and register the frontend host in the Appwrite project. Match the client and backend database, collection, and bucket IDs. |
| OpenCode integration | Configure `OPENCODE_CLI_PATH` or put the CLI on `PATH`. The worker is optional. |

The Appwrite setup script in `backend/` provisions the default development schema for a dedicated test project. Its collection permissions apply to signed-in users as a group. Review those permissions and use synthetic data during integration testing.

The PDF stack can use CPU OCR through RapidOCR. Choose **Local only** in the project or chat settings to keep grounded processing in the local path. Optional provider modes may send prompts, document excerpts, or page images to the configured provider. Local workspace mode controls sign-in and persistence. The browser can still load remote fonts, and uncached local embedding models can require a model download.

Use [`backend/app/config.py`](../backend/app/config.py) for the settings and default values. See the [security policy](../SECURITY.md) before making either service accessible beyond loopback.
