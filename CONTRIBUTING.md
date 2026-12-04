# Contributing

Use the [local setup](README.md#quick-start) to reproduce the behavior before making changes. Use synthetic PDFs and an empty local workspace when you can.

## Report issues and propose changes

Open a GitHub issue for a bug or feature request. For a bug, include your OS, Python and Node.js versions, the workspace mode, the steps needed to reproduce the issue, and what you expected. Remove credentials and personal content from logs, screenshots, and sample files. Follow the [security policy](SECURITY.md) for security reports.

For a pull request, explain the behavior you changed and how you checked it. Include a screenshot for a visible UI change. Update the setup or configuration docs when commands, defaults, or environment variables change.

## Run checks

GitHub Actions runs the backend suite and frontend build in separate jobs. Both jobs install dependencies without provider credentials.

Run the backend suite from `backend/` with your virtual environment active.

```sh
python -m pytest --no-cov -q
```

Omit `--no-cov` to also produce coverage reports. The end-to-end tests generate their PDF fixtures in `backend/eval/fixtures/`. Keep local documents, SQLite files, vector indexes, and generated artifacts out of commits.

Build the frontend from `frontend/`.

```sh
npm ci
npm run build
```

## Evaluate document retrieval

Run this command from `backend/` with the backend environment active.

```sh
python -m app.eval.run_eval --mode offline
```

The evaluation harness generates synthetic PDFs, uses separate local data paths, and writes reports to `backend/eval/output/`. The reports include ingestion time, page recall, and average query latency. Use the same fixture set when comparing changes.

For changes involving an optional provider, use a test account and report which integration you exercised. Use environment variables or ignored local environment files for credentials.

Follow the [code of conduct](CODE_OF_CONDUCT.md) in project discussions.
