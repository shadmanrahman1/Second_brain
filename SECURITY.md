# Security policy

## Reporting

Security reports apply to the latest tagged release and the current main branch.

Use [GitHub private vulnerability reporting](https://github.com/shadmanrahman1/Second_brain/security/advisories/new) to send a report. If the form is unavailable, ask [the maintainer](https://github.com/shadmanrahman1) for a private reporting channel without posting details in a public issue. Include the affected version or commit, the affected feature, the impact, and enough detail to verify the issue using synthetic data. Keep live credentials and personal documents out of the report.

## Deployment boundary

Run Second Brain as a single-user workspace on loopback. The local workspace API trusts the caller as the local user. The Appwrite integration provides cloud sign-in and optional storage or sync, while parts of the API still expose local-workspace behavior. Keep the backend and frontend off public interfaces and shared networks until access control and data isolation have been verified for that deployment.

Configure external AI, OCR, or sync services only for data you intend to send to those providers. Store API keys in the backend environment and back up local data to storage you control.
