# MedVision architecture

## Overview

```mermaid
flowchart LR
  subgraph Browser
    UI[Next.js 16 app<br/>React 19 · Tailwind · shadcn/ui]
  end
  subgraph Host
    WEB[Next.js server<br/>:3000 · rewrites /api/*]
    API[FastAPI<br/>:8000]
    WV[RQ worker: vision<br/>GPU imaging models]
    WL[RQ worker: llm<br/>RAG · reports · Q&A · treatment · comparison]
    OLL[Ollama<br/>qwen3-vl:8b-instruct]
    PG[(PostgreSQL)]
    RD[(Redis)]
    QD[(Qdrant)]
    FS[(Encrypted object store<br/>data/storage)]
  end
  EXT[[PubMed E-utilities · openFDA]]
  UI --> WEB --> API
  API --> PG & RD & FS
  RD --> WV & WL
  WV --> FS & PG
  WL --> QD & OLL & PG & EXT
```

* The browser only talks to the Next.js server; `/api/*` is rewritten to FastAPI, so the
  session cookie is first-party (`HttpOnly`, `SameSite=Strict`).
* Long-running work is queued in Redis (RQ). Two workers isolate GPU-bound image analysis
  (`vision`) from LLM/RAG work (`llm`), so a slow answer never blocks an analysis.
* Images are decoded once at upload into a canonical representation, encrypted (AES-256-GCM)
  and stored on disk; the database stores only metadata and structured results.

## Assistant orchestration (`backend/app/agent`)

MedVision presents one assistant; the three engines stay internal:

| Engine | Implementation |
|---|---|
| Disease Detection & Localization | `pipeline/` + `ai/` (vision worker); `services/study_analysis.ensure` keeps **one analysis per study and pipeline version** shared by every section and the assistant (reused when complete, joined while running, started only when missing; `POST /api/studies/{id}/analysis`) |
| Medical Language & Reasoning | `services/grounded.generate` (streamed), used by interpretation, reports, comparisons, treatment and knowledge answers |
| Medical Evidence Verification | `rag/verify` - every generated sentence checked against the cited evidence; dosing stripped |

* `agent/orchestrator.py` - a rule-based planner (instant, auditable) maps each request to *interpret*, *report*,
  *compare*, *treatment* or *knowledge*, runs the needed tools and records each step (shown in the chat as the
  assistant's work log). Comparisons find the same-patient prior via the patient reference or ask the user to choose.
* `agent/clinical.py` - the single clinical presentation layer: finding names, review state (clinician-confirmed
  only after an actual review), descriptive likelihood for calibrated outputs, locations, sizes and measured
  appearance, without component names or raw scores. Provenance remains in the stored analysis and in the
  "Technical details" / transparency views.
* Workflow: Study selection (shared `StudyPicker`, remembered across sections) → modality and input-format routing
  → image understanding (measured observations, outlined structures) → abnormality detection (triage-gated findings)
  → clinical interpretation (`clinical.py`) → knowledge retrieval → grounded, verified response.
* Latency: the llm worker runs jobs in-process (embedder and LLM warm), PubMed responses are cached, the literature
  search on a study's findings is prefetched after analysis, answers stream to the page.

## Backend layout (`backend/app`)

| Package | Responsibility |
|---|---|
| `core/` | settings, DB session, JWT/argon2 security, chunked AES-GCM store, audit log |
| `imaging/` | DICOM/NIfTI/raster decoding + de-identification (`io`), technical quality metrics, rendering (windowing, radiological orientation, overlays) |
| `ai/` | one adapter per model (`cxr`, `cxr_lesion`, `cxr_triage`, `cxr_disease` (config-driven disease classifier: members, thresholds, policy and overlay permissions from `data/models/medvision/cxr_disease_v1.json`), `mri_tumor_2d`, `ct_nodule`, `mri_brats`, `mammo_density`, `pathology`, `modality`), the GPU `manager`, and the `registry` of model cards |
| `pipeline/` | `analyze` (modality validation → handler → evidence), per-modality `handlers`, `registration` and `compare` |
| `rag/` | embeddings, Qdrant store, PubMed / MedlinePlus / openFDA clients, evidence typing (`sources`), retrieval and sentence-level verification |
| `llm/` | Ollama client |
| `services/` | ingestion, `diagnosis` view, `abnormality_info` (curated, cited reference descriptions), image-only reports + PDF/DOCX export, assistant (Q&A, knowledge), finding-driven treatment, retention, job dispatch |
| `api/routes/` | REST endpoints (auth, admin, studies, analyses, reports, assistant, compare, knowledge, treatment, evidence, system) |

## Image pipeline

1. **Upload** (`services/ingest.py`): files → `imaging/io.decode_upload`
   * DICOM: grouped by SeriesInstanceUID; multi-file series sorted by position along the slice
     normal; Rescale Slope/Intercept applied; MONOCHROME1 inverted; geometry built from
     ImageOrientation/ImagePosition and converted LPS → RAS. Only whitelisted technical tags are kept.
   * NIfTI 3D/4D (4D split into labelled series), PNG/JPEG/TIFF/BMP, ZIP archives.
   * Volumes are reoriented to RAS canonical voxel axes (`nibabel.as_closest_canonical`).
   * Modality: DICOM `Modality` tag (refined to CXR by body part/description) or the user's declaration.
2. **Analysis job** (`pipeline/analyze.py`)
   * BiomedCLIP zero-shot check of the declared modality and of non-medical content. Conflicts
     with a user declaration stop the analysis unless the user explicitly forces it.
   * Routed by `pipeline/routing.py` on **modality + body part + specimen type** (a workflow key such as
     `MICRO:malaria`, `PATH:breast`, `US:breast`, stored with the result as `route`; correcting any of the three makes
     earlier analyses outdated). `routing.py` is API-safe (no ML imports); the workflows run in the vision worker
     (`pipeline/workflows.py`, radiology in `pipeline/handlers.py`). The same table generates the capability matrix
     (`GET /api/capabilities`, Settings, docs/MODEL_CARDS.md).
   * **Specialist models** (`ai/specialist.py`): one config-driven implementation for classification (timm
     ConvNeXt), multi-class U-Net segmentation and Faster R-CNN detection; each model is `<stem>.json` + `<stem>.pt`
     in `data/models/medvision`, written by `scripts/train_specialist.py` (task adapters in
     `scripts/specialist_data.py`). Training, evaluation and inference share the preprocessing functions.
     `pipeline/specialist.py` holds the clinical wording of every class key (disease / benign / normal, urgency,
     reference text) and turns outputs into findings: temperature-scaled probabilities with a validated abstention
     threshold (below it: "indeterminate"), outlined regions (segmentation) and counted, boxed cells (detection).
   * Chest radiographs: anatomy, lesion model, label classifier, then the **triage** (normal / indeterminate /
     abnormal) plus the NIH-trained disease classifier (`ai/cxr_disease.py`, newest `cxr_disease_v*.json`); a
     finding is outlined by the ChestX-Det localiser only for categories that passed the localisation bar. Other
     radiology routes: chest radiographs → anatomy, lesion model, label
     classifier, then the **triage** (normal / indeterminate / abnormal) that decides which disease-pattern labels
     may be shown; brain MRI with four co-registered sequences → BraTS 3D segmentation, any other MRI (single
     JPEG/PNG/DICOM slice or one volume) → the single-image brain model (`pipeline/mr_single.py`; volumes slice by
     slice); CT volumes → nodule detection. Image types without a disease model are described only (measured
     observations plus a filtered non-diagnostic vision-language description, `agent/describe.py`) — no
     diagnostic findings are produced.
   * Handler-specific domain gates (CT aerated-lung volume; BraTS co-registration and skull-stripping checks).
   * Every result carries an overall `assessment`, plain-language `observations` (built only from measured outputs,
     `pipeline/observations.py`) and the outlined anatomical `structures` used by Image Analysis Evidence.
   * Outputs: `Finding`s (validated `primary` outputs vs secondary label scores, each with a measured-performance
     line), `Localization`s (detection / segmentation / tile classification / *attribution*), `Abnormality`s
     (one per localised region: localisation id + mask label value or box, location, size, metrics),
     `Measurement`s, `ModelRun`s with runtime and peak VRAM. Stage progress is published to the analysis row.
   * `GET /api/analyses/{id}` returns `result: null` until the job completes; `/diagnosis` assembles the
     Diagnosis view; `/overlay/{loc}?value=k` renders a single labelled region; `/label-boxes/{loc}?plane&index`
     returns each label's bounding rectangle on one slice in the same display pixels (the Anatomical Structures
     section anchors its name badges there, so a badge always sits on the drawn outline in any plane or slice).
   * `Context.build_image_evidence` turns positive findings into `IMG-n` evidence; Grad-CAM maps
     become separate *unverified* evidence items.

## Batch processing

`services/batch.py`, `api/routes/batches.py`, frontend `components/medvision/batch-panel.tsx` (Image Analysis "Run
All Analyses", Imaging Reports "Generate Reports for Selected Studies", Disease Diagnosis "Run Disease Diagnosis for
Selected Studies", Treatment "Generate All Treatment Summaries"). A batch is a persistent `batch_jobs` row with one
`batch_items` row per study (queued / processing / completed / failed / skipped / cancelled + reason). The vision
worker processes one item per RQ job and re-queues the next step, so interactive analyses run between items. Each
item reuses the study's current analysis or runs it in-process with the study's own workflow; report and treatment
items create their document on the llm queue (`batch_items.report_id` / `treatment_id`) and follow its status. A
treatment item uses all positive findings of the current analysis; a study without one gets the stored "no
abnormality" / "inconclusive" summary at once (nothing generated, no condition invented); studies without a
diagnostic workflow are skipped with the reason; a completed summary of the current analysis at the same detail level
is reused. Repeated requests return the running batch; studies already in another active batch are skipped; cancel
stops queued items (the running one finishes); retry re-queues failed/cancelled items; the vision worker re-queues
interrupted batches at start-up. Report and treatment batches carry an output depth (`short` / `balanced` /
`detailed`, chosen in the dialog, stored in `batch_jobs.options` and on every report / summary); it changes the report
sections and length and the treatment prompt's per-section length (`treatment.SECTION_LENGTH`), not only the token cap.

In the browser the dialog follows the batch (polling survives network errors) and closes by itself only when the
server reports a terminal state; a toast summarises completed / skipped / failed (failures: "Details" reopens the
dialog with Retry). Each section page shows its own history below the workspace (`section-history.tsx`: Image
Analysis, Disease Diagnosis, Imaging Reports, Treatment; newest first, "This study only" filter, link to the full
history page); it refreshes whenever a study of the batch finishes, without navigation or reload.

## Evidence system

All AI text outputs share `schemas/evidence.py`:

* `EvidenceItem` — `kind` ∈ {image, literature, guideline, unverified}, source, URL, date, excerpt,
  strength + basis (evidence-hierarchy heuristic from publication type), maturity
  (guideline / established / emerging / primary research), limitations, image locator.
* Retrieval (`rag/retrieve.py`): live PubMed search split into guidelines, systematic reviews and
  recent articles → abstracts cached in Qdrant → combined with the indexed MedlinePlus corpus →
  bge-small re-ranking with a relevance floor (0.55); retracted publications are dropped.
* Generation (`services/grounded.py`): the LLM sees only numbered evidence and must cite IDs.
* Verification (`rag/verify.py`): every sentence is checked for valid citation IDs and for
  embedding similarity to the cited passages → supported / weak / unsupported / not_required.
  Dosing statements are stripped. Evidence sufficiency (sufficient / limited / insufficient) is
  computed from the evidence mix and the share of unsupported sentences.
* `GET /api/evidence/{kind}/{id}` returns the same normalised bundle for analyses, reports,
  messages, comparisons and treatment briefs; the frontend `EvidenceViewer` renders it.

## GPU strategy (RTX 4070, 12 GB)

* The LLM (Ollama, Q4_K_M, ~7 GB with KV cache) and the vision models share one card.
* `ai/manager.py` keeps vision models under `MEDVISION_VISION_GPU_BUDGET_MB` (default 4 GB),
  evicts least-recently-used models, checks free VRAM before loading and falls back to CPU with a
  recorded warning; CUDA OOM during inference triggers eviction + retry, then CPU.
* When a vision model does not fit, the manager asks Ollama to unload its model (`keep_alive: 0`) if no
  LLM job is running; Ollama reloads it on the next request. Measured: chest CT 18 s on GPU instead of
  ≈ 10 min on the CPU fallback.
* 3D models run under `torch.autocast` (FP16). The nodule detector uses the bundle's 512×512×192 sliding
  window (CPM 0.818, ≈ 9 GB peak) and falls back to 256×256×128 (CPM 0.772, ≈ 2 GB) on CUDA OOM or a busy
  card; the window used is stored with the result. Cached CUDA blocks are released after each volume.
* Embeddings (bge-small) run on CPU.
* The vision worker runs jobs in its own process (RQ `SimpleWorker`): loaded models stay cached between analyses and
  batch items instead of being reloaded from disk for every job. LRU eviction and the idle thread
  (`worker.release_idle_gpu`, 60 s without a vision job) park `nn.Module`s in CPU RAM (moved back in milliseconds) so
  the card is returned to the LLM; wrappers with their own device state are dropped instead.

## Frontend (`frontend/src`)

* `app/(app)/*` — Dashboard, Image Library, Image Analysis, Disease Diagnosis, Imaging Reports (+ `all`), Findings
  Review, Comparative Analysis (+ `history`), Ask Medical AI, Treatment (+ `summaries`), Medical Knowledge, Analysis
  History, Urgent Studies (`urgent-studies`, from the dashboard tile and alert, and the Disease Diagnosis header), Image Analysis History (`analysis/history`,
  stored analyses reopened via `/analysis?analysis=<id>` without re-running); Account (tabs Profile, User Management,
  User Activity, Audit Logs, each shown only with its permission; `account/users/[id]` = permissions, record access
  scope and shared records) and Settings (General, System & AI Infrastructure, AI Transparency) are reached from the
  header's user menu (Account / Settings / Sign out). Back from a report, comparison or treatment summary opens a fresh
  section page (`?fresh=1` → `useFreshWorkspace` clears remembered selections). Secondary pages carry a Back arrow (`PageHeader back=`).
  `components/medvision/app-shell.tsx` holds one permission table that drives the sidebar and a route guard for direct
  URLs; `data-table.tsx` + `usePersistentState` give the history tables search, filters and sorting that persist.
* `app/(auth)/*` — Sign in and a separate Register an Account page. Registering continues to `/login?registered=1|pending` (success message, address prefilled from sessionStorage); the Sign In form validates the e-mail format first, then shows the API's failure code under the relevant field (*Invalid Email*, *User Not Registered* with a Register link, *Invalid Password*) or above the button (awaiting approval, deactivated, attempt limits, server errors, network failures); `ApiError.code` carries the code.
* Image Analysis reads `GET /analyses/{id}/description` (`services/image_description.py`): modality, image
  characteristics, quality, anatomy, anatomical measurements and outlines only. Disease names, abnormality outlines and
  assessments are served only to Disease Diagnosis / Findings Review.
* Settings > System & AI Infrastructure reads `GET /system/infrastructure`: NVML GPU metrics (in Docker measured by
  the GPU-attached vision worker and published as a Redis heartbeat, `services/telemetry.py`), host CPU/RAM from
  `/proc`, timed health checks of every service, RQ registries, Ollama `/api/ps`, recorded analysis and LLM latencies.
* `app/(app)/error.tsx` — segment error boundary: a page exception renders an in-app "Try again" card instead of
  Next's root error screen (whose Reload/Back buttons reload the document and lose state).
* `components/medvision/` — `StudyPicker` / `useSelectedStudy` / `useStudyAnalysis` (one study selector for every
  section; the selection follows the user; the shared analysis is reused), `ImageViewer` (server-rendered slices,
  zoom/pan, window/level, three planes, overlays, single-region highlight, synchronised views), `GroundedText`
  (numbered source citations; verification summarised in one note), `ChatWorkspace`, `EvidenceViewer` (technical
  and knowledge views), primitives.
* `proxy.ts` gates pages on the session cookie; the backend authorises every API call.

## Data model

`User`, `Study` → `Series`, `Analysis` (structured result JSON + clinician reviews), `Report`,
`Conversation` → `Message`, `Comparison`, `TreatmentBrief` (+ clinician sign-off),
`KnowledgeSource`, `AuditLog`. Tables are created on start-up (`init_db`).
