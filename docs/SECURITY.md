# Security, privacy and data protection

MedVision is research software. It is not certified for clinical use, and an operator who
deploys it with real patient data is responsible for the applicable regulations (HIPAA, GDPR,
local law). The controls below are implemented and tested (`backend/tests/test_security.py`).

## Identity and access

| Control | Implementation |
|---|---|
| Passwords | argon2id (`argon2-cffi`), minimum 10 characters |
| Sessions | HS256 JWT in an `HttpOnly`, `SameSite=Strict` cookie (`Secure` when `MEDVISION_COOKIE_SECURE=true`), 8 h lifetime. "Remember me" (on by default) keeps the cookie for that lifetime; off, it is a browser-session cookie. The token's own expiry is the same either way |
| Permissions | Feature × action, enforced by the API on every request (`core/security.py`: `require_perm`, `require_any_perm`, `require_view`, `ensure_access`, `owned_by_scope`) and mirrored by the sidebar, cards, actions and a route guard: Dashboard (`dashboard.view`), Image Library (`studies.view/create/edit/delete`), Image Analysis (`analysis.view/run`), Disease Diagnosis (`diagnosis.view`), Imaging Reports (`reports.view/create/delete`), Findings Review (`findings.view/review`), Comparative Analysis (`comparisons.view/create/delete`), Ask Medical AI (`assistant.use`), Treatment (`treatment.view/create/delete`), Medical Knowledge (`knowledge.view`), Analysis History (`history.view`), User Management (`users.manage`), Audit Logs (`audit.view`), System & AI Infrastructure (`system.info`, `system.utilization`, `system.inference`, `system.health`, `system.configure`; every section of `/system/infrastructure` is returned only with its own permission) |
| Roles | **Administrator** (every permission, always), **Manager** (all clinical work incl. review, all users' data, administrative information; no user or system administration), **Standard User** (own data: view, create, edit, delete, analyse, ask), **Read-Only User** (view every section's records). Individual overrides grant or revoke single permissions on top of the role defaults (stored as `{"grant": [...], "revoke": [...]}`), edited on the User Permissions page; earlier permission ids and explicit sets are migrated at start-up with the same effective access |
| User management | Administrators (or users granted Manage Users) create users and managers, edit name / e-mail / role, set permissions on a dedicated page, activate/deactivate accounts, approve registrations and reset access. Accounts start with a one-time temporary password (shown once, stored only as an Argon2 hash); the API refuses everything except the password change until it is replaced. Deactivation, access reset and password change end all existing sessions (token version in the JWT) |
| Registration | Public registration creates a Standard User that stays inactive until an administrator approves it (`MEDVISION_REGISTRATION_REQUIRES_APPROVAL`, default true; `MEDVISION_ALLOW_REGISTRATION=false` disables it). Registration never grants review or administrative permissions; passwords need 10+ characters with a letter and a number |
| Privilege escalation | Only administrators assign the Administrator or Manager role or change those accounts; a delegated user manager can grant only permissions it holds and never Manage Users / System Settings; nobody changes their own role, permissions or activation; at least one active administrator always remains (`tests/test_rbac.py`) |
| Record access | **View never grants all records.** Three scopes: Own records (default), Own + explicitly shared records (`records.shared`), All records (`records.all`, administrators only). Administrators share specific studies or comparisons with a user (`record_shares`); a shared study includes its images, analyses, reports and treatment summaries, read-only. Records outside the scope return `404` so existence is not disclosed; opening a shared record is audited (`record.shared_access`); conversations are always private to their owner |
| Deletion of users | Soft delete (`deleted_at`; the e-mail address is released as `deleted-<id>@deleted.invalid`), sessions end, the account disappears from lists, audit history is kept; deleting the last active administrator or yourself is refused |
| Audit vs activity | `core/audit.py` separates security-relevant audit events (account, role, permission and sharing changes, failed sign-ins, deletions, reviews, system actions; `audit.view`) from ordinary user activity (sign-in, uploads, analyses, generation); each is its own tab and API kind (`/admin/audit?kind=audit|activity`, own activity via `/auth/activity`) |
| First user | becomes admin; later self-registration can be disabled (`MEDVISION_ALLOW_REGISTRATION=false`) |
| Sign-in | Registration never signs in: every account, including the first administrator, signs in explicitly on the Sign In page, which reports the outcome of registering (ready, or awaiting approval). Sign In names each failure after a database lookup (`/api/auth/login`, detail `{code, message}`): malformed address → 422 *Invalid Email* (checked in the browser first, then by the API); no account → 401 `user_not_registered` *User Not Registered* (with a link to Register an Account); wrong password → 401 `invalid_password` *Invalid Password*; correct password but awaiting approval → 403 `pending_approval`; correct password but deactivated → 403 `account_disabled`. Approval and deactivation are only revealed with the correct password. **Trade-off:** naming the failure tells anyone which e-mail addresses have accounts (account enumeration); this was the owner's explicit choice. Mitigations: unknown addresses are verified against a dummy Argon2 hash (same response time), answers for unknown addresses are limited separately (10 per client and 100 overall per 15 min; these limits never block existing accounts), and every failure is audited. `MEDVISION_SPECIFIC_SIGN_IN_ERRORS=false` returns one generic 401 *Incorrect email or password* for every failure instead (recommended for any internet-facing deployment) |
| Attempt limits | `core/ratelimit.py`, Redis counters shared by all API workers (in-process fallback when Redis is down): 5 failed sign-ins per e-mail address and client in 15 min, 20 per e-mail address from any client (client addresses come from the web server's `X-Forwarded-For`, which a client can set, so the per-client limits are best-effort and this one is not), 30 failed sign-ins per client across addresses, 10 sign-ins with unregistered addresses per client and 100 overall (enumeration), 20 registrations per client per hour, 5 wrong current passwords per account; then 429 with `Retry-After`. Limits are `MEDVISION_LOGIN_MAX_FAILURES`, `MEDVISION_LOGIN_ACCOUNT_MAX_FAILURES`, `MEDVISION_LOGIN_CLIENT_MAX_FAILURES`, `MEDVISION_LOGIN_WINDOW_S`, `MEDVISION_REGISTER_CLIENT_MAX`, `MEDVISION_LOGIN_UNKNOWN_CLIENT_MAX`, `MEDVISION_LOGIN_UNKNOWN_GLOBAL_MAX`. Identifiers are hashed in Redis. Failed sign-ins (`user.login_failed` with reason `unknown_account` / `wrong_password` / `inactive`), limited attempts and failed password changes are audit events; passwords and hashes are never logged |
| CSRF | SameSite=Strict cookie plus an `Origin` allow-list on all state-changing requests |
| Headers | `X-Content-Type-Options`, `Referrer-Policy: no-referrer`, `X-Frame-Options: DENY`, `Permissions-Policy`, `Cache-Control: no-store` on API responses |

* **Batch operations** (`/api/batches`) need the same permissions as the single action (`analysis.run`;
  `analysis.run` + `diagnosis.view`; `reports.create`). Every selected study is checked with the normal record-scope
  rules (a study outside the user's scope returns 404 and nothing is queued); batches are listed only to the user who
  started them, and only that user can cancel or retry them. Results are stored as ordinary analyses and reports owned
  by the study's owner, so the existing access rules apply to them. Batch creation, cancellation and retry are audited.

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

* No multi-factor authentication or SSO. Attempt limits are temporary (15 min windows), not a permanent lockout; specific sign-in messages reveal which addresses are registered unless `MEDVISION_SPECIFIC_SIGN_IN_ERRORS=false`; there is no self-service password recovery (administrators reset access).
* Database and Qdrant contents are not application-encrypted (rely on disk encryption).
* No automated de-identification of pixel data (burned-in annotations) or of free-text notes users type.
* No formal penetration test has been performed.
