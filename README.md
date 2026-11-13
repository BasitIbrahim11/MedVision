# MedVision

**AI-assisted medical imaging and evidence-based clinical decision support — built so that every
output can be traced to a model output or a retrieved source.**

MedVision analyses medical images with specialised, published models, localises what those models
actually detect or segment, writes structured reports, answers image-grounded and general medical
questions, compares studies over time, and summarises guideline-based management. A language model is
used only to *word* things; it never produces a finding, and every sentence it writes is checked against
the evidence it cites. Users interact with one clinical assistant; the detection, reasoning and evidence engines
stay internal, with their provenance available in "Technical details" and Settings → AI transparency.

> **Research and decision-support software. Not a medical device, not clinically validated.** All
> outputs require review by a qualified clinician. See [docs/CAPABILITIES.md](docs/CAPABILITIES.md) for
> exactly what is and is not validated.

## What it does

| Area | Implementation |
|---|---|
| Upload | DICOM (single, series, ZIP), NIfTI (3D/4D), PNG/JPEG/TIFF/BMP; DICOM headers reduced to technical tags; AES-256-GCM encryption at rest |
| Modality validation | DICOM tag / user declaration checked by BiomedCLIP zero-shot (0 % / 0.7 % false acceptance as CXR / CT on 1 772 test images); non-medical and unsupported inputs are declined |
| Chest X-ray | Triage (normal / indeterminate / abnormal) over the MedVision lesion model and TorchXRayVision outputs, validated on held-out internal and external sets; airspace consolidation and tuberculosis-pattern labels only on abnormal films; segmented lesion regions located by lung zone; ChestX-Det anatomy (14 structures) and cardiothoracic ratio |
| Chest CT | MONAI 3D RetinaNet lung-nodule detection with 3D boxes, size, side/zone; CPM 0.818 on LUNA16 subset0 |
| Brain MRI | Single images and slices (JPEG/PNG/DICOM, any sequence): MedVision single-image model — tumour presence, outline and likely type (meningioma / glioma / pituitary), trained on public data with patient-held-out evaluation; four co-registered sequences (T1c/T1/T2/FLAIR): MONAI SegResNet 3D glioma sub-regions with volumes |
| Mammography | MONAI breast-density (BI-RADS A–D) — density only |
| Histopathology | MONAI Camelyon16 tile classifier → tumour-probability tile map and region box |
| Image Analysis / Disease Diagnosis | Image Analysis: measured observations + Evidence listing outlined anatomical structures and abnormalities, each highlighted alone. Disease Diagnosis: each supported finding with explanation, visible characteristics and its main region highlighted; plain statement when nothing is found or nothing can be outlined |
| Viewer | Zoom/pan, window/level presets, axial/coronal/sagittal, masks/contours/boxes/heatmaps with per-layer source labels, original-vs-annotated toggle, synchronised comparison |
| Imaging reports | Clinical report of the selected image (examination, quality, overall assessment, anatomical findings, abnormality locations/size/appearance, measurements, impression, differentials, sources); marked AI-generated; clinician-confirmed findings appear only after a real review; PDF and DOCX export |
| Ask Medical AI (assistant) | One assistant for any study in the Image Library: interprets findings, writes reports, compares with another study, summarises clinical management; reuses the study's shared analysis; streamed answers with numbered sources (general questions: Medical Knowledge) |
| Comparative Analysis | Image A vs image B, large side-by-side viewers; anatomical similarities and differences, abnormality comparison, measured changes where reliable (registration, lung density zones, lesion extent, nodule size, tumour volume), comparative clinical impression, comparability limits |
| Medical Knowledge | RAG over NIH MedlinePlus (1 016 topics indexed) + live PubMed (guidelines, systematic reviews, research), labelled established / guideline / emerging |
| Treatment & Clinical Management | Prepared automatically for the conditions supported by the selected image: established management, medicines and their roles, non-surgical/surgical approaches, follow-up, urgent-care signs; citations, official label excerpts, no doses; normal or inconclusive images are explained instead |
| Evidence and citations | Numbered sources under every generated text; sentence-level verification summarised in one note; full evidence model (image / literature / guideline / unverified, strength, dates) in Medical Knowledge and the administrator technical view |
| Platform | FastAPI, RQ workers (vision / llm), PostgreSQL, Redis, Qdrant, Ollama (qwen3-vl:8b-instruct), Next.js 16, Docker Compose, audit log, roles, retention, secure deletion |

## Measured performance (MedVision's own evaluations)

| Model | Data | Result |
|---|---|---|
| CXR TB-pattern abnormality (trained here) | Shenzhen held-out test (99) | Accuracy 92.9 %, sensitivity 90.0 %, specificity 95.9 %, AUROC 0.962 |
| same, **external** | Montgomery (138) | **Accuracy 64.5 % (sensitivity 15.5 %)**, AUROC 0.809 — threshold does not transfer; 72.5 % after site calibration |
| Previous CXR rule (any label ≥ 0.5) | same images | Accuracy 47.5 % / 44.9 % (specificity 6 % / 5 %) |
| CXR lesion localisation | Shenzhen test (191 lesions) | Lesion sensitivity 63 % at 0.52 false regions/image; Dice 0.50 (radiologist-vs-radiologist 0.60) |
| CXR lung segmentation | Montgomery (138) | Dice 0.868 (95% CI 0.864–0.872) |
| CXR classifier | PneumoniaMNIST paediatric (624) | AUROC consolidation 0.949, lung opacity 0.944, pneumonia 0.716 |
| CT nodule detection | LUNA16 subset0 (89 scans, 112 nodules) | CPM 0.818; sensitivity 0.84 at 1.2 FP/scan |
| Brain tumour segmentation | MSD Task01, 40 cases (overlaps training data) | Dice WT 0.899 / TC 0.823 / ET 0.787 (reproduces published) |
| Modality recognition | 10 modalities (1 772 images) | macro top-1 0.946 |

Full methodology, caveats and negative results (e.g. a rejected autoencoder OOD gate) are in
[docs/EVALUATION.md](docs/EVALUATION.md); model cards in [docs/MODEL_CARDS.md](docs/MODEL_CARDS.md).

## Quick start

```bash
cp .env.example .env && python3 scripts/generate_secrets.py   # paste secrets into .env
cd backend && uv sync && cd ..
PYTHONPATH=backend backend/.venv/bin/python scripts/download_models.py
ollama pull qwen3-vl:8b-instruct
docker compose up -d postgres redis qdrant
backend/.venv/bin/python scripts/manage.py ingest-medlineplus   # after downloading the XML (see COMMANDS.md)
cd frontend && npm ci && npm run build && cd ..
scripts/dev-services.sh start                                    # http://127.0.0.1:3000
```

Docker (full stack, after the `.env`, weights and Ollama steps above):
`docker compose build` → `docker compose up -d` → http://127.0.0.1:3000; stop with `docker compose down`
(`down -v` also deletes the database and knowledge-index volumes). Every command is documented in
[COMMANDS.md](COMMANDS.md).

## Documentation

* [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — components, pipelines, evidence system, GPU strategy
* [docs/CAPABILITIES.md](docs/CAPABILITIES.md) — implemented vs validated, limitations, remaining work
* [docs/EVALUATION.md](docs/EVALUATION.md) — datasets, metrics, results
* [docs/MODEL_CARDS.md](docs/MODEL_CARDS.md) — intended use, training data, licences (generated)
* [docs/SECURITY.md](docs/SECURITY.md) — privacy, de-identification, access control, known gaps
* [COMMANDS.md](COMMANDS.md) — installation, running, Docker, tests, evaluation, maintenance

## Repository layout

```
backend/   FastAPI app (app/), tests (tests/), uv project
frontend/  Next.js 16 + TypeScript + Tailwind + shadcn/ui (base-nova)
scripts/   model download, evaluation, management CLI, dev-service runner
docker/    Dockerfiles; docker-compose.yml at the root
docs/      architecture, capabilities, evaluation, model cards, security
data/      (git-ignored) weights, datasets, encrypted storage, evaluations, logs
```

## Licences

MedVision code: see repository owner. Each model carries its own licence and data terms
(Apache-2.0 / MIT for weights used here; several training datasets are research-only) — see
[docs/MODEL_CARDS.md](docs/MODEL_CARDS.md) before any commercial use.
