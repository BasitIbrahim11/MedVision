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
| `ai/` | one adapter per model (`cxr`, `cxr_lesion`, `ct_nodule`, `mri_brats`, `mammo_density`, `pathology`, `modality`), the GPU `manager`, and the `registry` of model cards |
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
   * Routed by modality **and the data actually present**: chest radiographs → anatomy, lesion model, label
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
     Diagnosis view; `/overlay/{loc}?value=k` renders a single labelled region.
   * `Context.build_image_evidence` turns positive findings into `IMG-n` evidence; Grad-CAM maps
     become separate *unverified* evidence items.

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

## Frontend (`frontend/src`)

* `app/(app)/*` — Dashboard, Image Library, Image Analysis, Disease Diagnosis, Imaging Reports, Comparative
  Analysis, Ask Medical AI, Treatment, Medical Knowledge, Analysis History, Account, Settings; `technical/[id]`
  (administrators: raw outputs, models, quality, evidence and clinician review controls).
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
