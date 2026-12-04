# Second Brain

[![CI](https://github.com/shadmanrahman1/Second_brain/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/shadmanrahman1/Second_brain/actions/workflows/ci.yml)

Second Brain is a local-first research workspace. Ask questions about your PDFs, inspect citations next to the conversation, and keep your documents and notes organized by project.

![Second Brain workspace with a chat response, its citation, and the cited PDF page](docs/images/workspace.png)

## Features

- Organize documents, conversations, and project notes in one workspace.
- Search uploaded PDFs and inspect cited pages beside the chat.
- Start with SQLite and local document search, without an account or API key.
- Use the agent runtime to retrieve evidence and run research tools with configurable model and privacy settings.
- Connect your own provider for generative chat, OCR, web search, or Appwrite sync.

## Quick start

Install Python 3.12 and Node.js 22 with npm 10.

```sh
git clone https://github.com/shadmanrahman1/Second_brain.git
cd Second_brain
```

Start the backend and frontend from the repository root in separate terminals.

**Backend on macOS or Linux**

```sh
cd backend
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Backend on Windows PowerShell**

```powershell
Set-Location backend
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Frontend**

```sh
cd frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Open <http://127.0.0.1:5173> and choose **Continue in Local Workspace**. Open a chat, upload a text PDF, and wait for it to finish processing. Ask a question about the document and select a citation in the response to inspect the source.

The backend exposes a health response at <http://127.0.0.1:8000/health> and interactive API documentation at <http://127.0.0.1:8000/docs>.

## Configuration

Local mode uses built-in settings. For optional integrations, copy the appropriate `.env.example` to `.env` in the same directory and edit your local copy.

| File | Settings |
| --- | --- |
| `backend/.env` | Server-side provider keys, document indexing, Appwrite and OCR integration |
| `.env` at the repository root | Vite API URL and optional browser-facing Appwrite settings |

Keep provider keys on the backend. Vite exposes every `VITE_*` variable to the browser. See the [configuration guide](docs/configuration.md) for service dependencies, local data paths, and privacy settings.

## Documentation

- [Architecture and agent harness](docs/architecture.md)
- [Configuration and data storage](docs/configuration.md)
- [Contributing and running checks](CONTRIBUTING.md)
- [Security policy and deployment boundary](SECURITY.md)
- [Third-party frontend attributions](frontend/ATTRIBUTIONS.md)

## License

Second Brain is licensed under the [GNU Affero General Public License v3.0 only](LICENSE). Third-party components are available under their respective licenses.
