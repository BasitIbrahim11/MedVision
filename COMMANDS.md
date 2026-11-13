# MedVision command reference

All commands are run from the repository root unless a `cd` is shown.
`PY` below means `backend/.venv/bin/python`.

## 1. Prerequisites

```bash
# NVIDIA driver + CUDA-capable GPU (tested: RTX 4070 12 GB, driver 580), Docker + Compose,
# NVIDIA Container Toolkit (GPU in containers), Node.js >= 20.9, Python 3.12, uv, Ollama.
nvidia-smi                      # GPU visible?
docker info | grep -i nvidia    # nvidia runtime registered for containers?
ollama --version                # local LLM server installed?
```

## 2. One-time setup

```bash
# Secrets: generate and paste into .env (copy the template first)
cp .env.example .env
python3 scripts/generate_secrets.py          # prints MEDVISION_JWT_SECRET / MEDVISION_STORAGE_KEY / POSTGRES_PASSWORD
# Back up MEDVISION_STORAGE_KEY: without it the encrypted images cannot be read.

# Backend Python environment (PyTorch CUDA 12.8 wheels)
cd backend && uv sync && cd ..               # add --no-dev for production

# Model weights (~2 GB) -> data/models + SHA-256 lock file
PYTHONPATH=backend $PY scripts/download_models.py
PYTHONPATH=backend $PY scripts/download_models.py --only cxr   # one group: cxr|biomedclip|embedder|ct_nodule|mri_brats|mammo_density|pathology_tumor
$PY scripts/manage.py verify-weights          # verify hashes against data/models/weights.lock.json

# Local LLM used for wording/synthesis (6.2 GB)
ollama pull qwen3-vl:8b-instruct

# Frontend dependencies
cd frontend && npm ci && cd ..
```

## 3. Knowledge base (RAG)

```bash
# Download the current NIH MedlinePlus health-topics XML (public domain) and index it into Qdrant
mkdir -p data/knowledge && cd data/knowledge
curl -sL https://www.medlineplus.gov/xml.html | grep -oE 'mplus_topics_compressed_[0-9-]+\.zip' | head -1 \
  | xargs -I{} curl -sLO https://www.medlineplus.gov/xml/{}
unzip -o mplus_topics_compressed_*.zip && rm mplus_topics_compressed_*.zip && cd ../..
$PY scripts/manage.py ingest-medlineplus                      # newest XML in data/knowledge (~1.5 min, CPU)

# Pre-index PubMed literature for a topic (questions also search PubMed live)
$PY scripts/manage.py ingest-pubmed "lung nodule follow-up" --max 30
```

## 4. Run for development (native processes)

```bash
docker compose up -d postgres redis qdrant      # infrastructure only (ports bound to 127.0.0.1)
                                                # (stop the app containers first if the full stack is running)
cd frontend && npm run build && cd ..           # production build of the web app
scripts/dev-services.sh start                   # API :8000, vision worker, llm worker, web :3000
scripts/dev-services.sh status                  # which processes are running
scripts/dev-services.sh logs                    # follow data/logs/*.log
scripts/dev-services.sh restart                 # after backend code changes or a new frontend build
scripts/dev-services.sh stop

# Frontend hot-reload instead of the production build (API must be running)
cd frontend && MEDVISION_API_URL=http://127.0.0.1:8000 npm run dev

open http://127.0.0.1:3000                      # first registered account becomes admin
curl -s http://127.0.0.1:8000/api/health | python3 -m json.tool   # dependency health
```

## 5. Run with Docker (full stack)

```bash
docker compose build        # build medvision-backend (CUDA PyTorch) and medvision-frontend images
docker compose up -d        # start postgres, redis, qdrant, api, worker-vision (GPU), worker-llm, frontend
                            #   -> http://127.0.0.1:3000 ; first registered account becomes admin
docker compose ps           # status; every service should be "Up" (api/workers "healthy")
docker compose logs -f api worker-vision worker-llm   # follow logs
docker compose down         # stop and remove containers; database, vector index and queue volumes are KEPT
docker compose down -v      # stop AND delete those volumes: users, studies, analyses, reports, knowledge index
```
* Prerequisites on the host: `.env` with secrets (section 2), model weights in `data/models`, Ollama
  running with `qwen3-vl:8b-instruct`. App containers use host networking to reach Ollama on 127.0.0.1:11434.
* `data/` is a bind mount, not a volume: weights, datasets and the encrypted image store survive
  `down -v`. After `down -v` the stored images no longer have database records; delete them with
  `rm -rf data/storage` for a clean reset (the files are encrypted and unreadable without their records).
* After `down -v` the llm worker re-indexes MedlinePlus automatically on start (~2 min) from
  `data/knowledge/mplus_topics_*.xml`.
* Code changed? `docker compose up -d --build` rebuilds and restarts in one step.
* Native development instead (section 4) needs the app containers stopped first: `docker compose stop api worker-vision worker-llm frontend`.

## 6. Tests

```bash
cd backend
$PY -m pytest -m "not models and not network and not integration"   # fast suite: imaging, security, evidence, exports
$PY -m pytest -m models          # real model inference (needs weights; GPU optional), incl. Montgomery CXR e2e
$PY -m pytest -m network         # live PubMed E-utilities
$PY -m pytest                    # everything
.venv/bin/ruff check . ../scripts && .venv/bin/ruff format --check app ../scripts   # lint / format check
cd ../frontend && npm run lint && npm run typecheck && npm run build                 # frontend checks
```

## 7. Evaluation (writes data/evaluations/*.json, shown in Settings → Model registry)

```bash
cd scripts && export PYTHONPATH=../backend
$PY evaluate_cxr_segmentation.py     # PSPNet lung Dice on Montgomery (data/datasets/montgomery)
$PY evaluate_cxr_classifier.py       # xrv AUROC/sens/spec/ECE on PneumoniaMNIST (data/datasets/medmnist)
$PY evaluate_cxr_ood.py              # experiment: autoencoder OOD gate (rejected, AUROC 0.43; not used by the app)
$PY evaluate_ct_nodules.py --patch 512 512 192   # FROC/CPM on LUNA16 subset0, default window (~10 GB VRAM: unload Ollama first)
$PY evaluate_ct_nodules.py           # same with the reduced 256x256x128 fallback window
curl -s http://127.0.0.1:11434/api/generate -d '{"model":"qwen3-vl:8b-instruct","keep_alive":0}'   # free the LLM's VRAM
$PY evaluate_brats.py                # Dice on MSD Task01 BrainTumour (overlaps BraTS training data - see notes)
$PY evaluate_modality.py             # BiomedCLIP modality recognition across 10 modalities + acceptance-rule sweep
# CXR lesion model (TB-pattern + lesion segmentation): NLM Shenzhen set with radiologist lesion masks
#   download CXR_png/, Annotations/masks/, Annotations-2/masks/ from
#   https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Shenzhen-Hospital-CXR-Set/
#   into data/datasets/shenzhen (Montgomery: data/datasets/montgomery, see evaluate_cxr_segmentation.py)
$PY train_cxr_lesion.py --epochs 60  # ~12 min on an RTX 4070 (unload Ollama first); writes data/models/medvision/
$PY evaluate_cxr_lesion.py           # thresholds on validation only -> held-out Shenzhen test + external Montgomery
$PY generate_model_cards.py          # regenerate docs/MODEL_CARDS.md from the registry + results
```
Dataset download commands are listed in each script's docstring and in docs/EVALUATION.md.

## 8. Maintenance

```bash
$PY scripts/manage.py purge-expired          # apply MEDVISION_RETENTION_DAYS now (normally every 24 h)
$PY scripts/manage.py verify-weights         # detect tampered or corrupted model weights
docker compose exec postgres pg_dump -U medvision medvision > backup.sql      # database backup
tar czf storage-backup.tgz data/storage      # encrypted image store backup (useless without the storage key)
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv -l 2          # watch GPU while analysing
curl -s -b cookies.txt http://127.0.0.1:8000/api/system/gpu                   # GPU + queue status via API (logged in)
ollama ps                                    # is the LLM loaded, and how much VRAM it holds
```
