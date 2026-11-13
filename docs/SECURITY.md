# Security, privacy and data protection

MedVision is research software. It is not certified for clinical use, and an operator who
deploys it with real patient data is responsible for the applicable regulations (HIPAA, GDPR,
local law). The controls below are implemented and tested (`backend/tests/test_security.py`).

## Identity and access

| Control | Implementation |
|---|---|
| Passwords | argon2id (`argon2-cffi`), minimum 10 characters |
| Sessions | HS256 JWT in an `HttpOnly`, `SameSite=Strict` cookie (`Secure` when `MEDVISION_COOKIE_SECURE=true`), 8 h lifetime |
| Roles | `admin` (users, audit log, all data), `clinician` (own data, confirm/reject findings, sign off management briefs), `researcher` (own data, no clinical sign-off) |
| Ownership | every study, analysis, report, conversation, comparison and brief is scoped to its owner; other users get `404` so existence is not disclosed; admins can see all |
| First user | becomes admin; later self-registration can be disabled (`MEDVISION_ALLOW_REGISTRATION=false`) |
| CSRF | SameSite=Strict cookie plus an `Origin` allow-list on all state-changing requests |
| Headers | `X-Content-Type-Options`, `Referrer-Policy: no-referrer`, `X-Frame-Options: DENY`, `Permissions-Policy`, `Cache-Control: no-store` on API responses |

## Data protection

* **De-identification at upload.** DICOM headers are not stored. Only technical attributes in
  `imaging/io.py::SAFE_DICOM_TAGS` are kept (modality, body part, spacing, acquisition
  parameters, sex, age — ages over 89 are aggregated to "90+"). Names, IDs, birth dates and study
  dates are discarded (`MEDVISION_KEEP_STUDY_DATES=true` keeps StudyDate if the deployment needs it).
  **Burned-in pixel text is not removed**; DICOM `BurnedInAnnotation=YES` produces a warning.
* **Encryption at rest.** All image arrays and model artefacts (masks, heatmaps, registered images)
  are encrypted with AES-256-GCM in 4 MB authenticated chunks (`core/crypto.py`). The key comes
  from `MEDVISION_STORAGE_KEY`; production refuses to start without it. Database fields contain
  no pixel data. Postgres/Qdrant volumes should additionally sit on encrypted disks.
* **Secure deletion.** Deleting a study overwrites every encrypted file with random bytes before
  unlinking, cascades all derived records and writes an audit entry.
* **Retention.** `MEDVISION_RETENTION_DAYS=N` makes the vision worker securely purge studies older
  than N days every 24 h (also `scripts/manage.py purge-expired`).
* **Audit log.** Registration, logins (including failures), uploads, study views, analysis runs and
  views, clinician reviews, report exports, management sign-off, knowledge ingestion and all deletions.
* **Data minimisation for external services.** Images never leave the server. Only search keywords
  (question text and finding labels) are sent to NCBI PubMed, and generic drug names to openFDA.
  The LLM runs locally in Ollama.
* **Network exposure.** Docker publishes Postgres/Redis/Qdrant on 127.0.0.1 only. Put a TLS
  reverse proxy in front of port 3000 for any non-local use and set `MEDVISION_COOKIE_SECURE=true`.

## Model supply chain

`scripts/download_models.py` records SHA-256 hashes of all weights in
`data/models/weights.lock.json`; `scripts/manage.py verify-weights` checks them. Model loading
never downloads ImageNet weights at runtime (`pretrained=False`), and the containers run with
`HF_HUB_OFFLINE=1`.

## Known gaps

* No multi-factor authentication or SSO; no account lockout after repeated failed logins.
* Database and Qdrant contents are not application-encrypted (rely on disk encryption).
* No automated de-identification of pixel data (burned-in annotations) or of free-text notes users type.
* No formal penetration test has been performed.
