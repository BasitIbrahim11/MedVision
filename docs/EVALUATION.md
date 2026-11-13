# Evaluation

Every number in this document was produced by a script in `scripts/` on public data and is stored,
with its environment and per-case results, in `data/evaluations/*.json`. Nothing here is a clinical
validation: the datasets are retrospective, public and small, and several differ from intended use.
Published figures from model authors are listed separately in [MODEL_CARDS.md](MODEL_CARDS.md).

Hardware: NVIDIA RTX 4070 12 GB, PyTorch 2.11 + CUDA 12.8, Ubuntu (see `environment` in each JSON).

## Summary

| Component | Dataset (n) | Independent of training data? | Key result |
|---|---|---|---|
| **CXR triage normal / indeterminate / abnormal (deployed decision layer, 2026-11-09)** | Shenzhen test 99, Montgomery 138, PneumoniaMNIST test 624 | Yes (fitted on Shenzhen val + PneumoniaMNIST train; cut-offs chosen on validation) | Accuracy when decided **84.5 % / 85.4 % / 92.2 %**, indeterminate 15 / 25 / 24 %; binary accuracy 79.8 / 71.7 / 84.9 % vs **67.7 / 43.5 / 64.4 %** for the previous rule (specificity 0.41 / 0.03 / 0.05 → 0.71 / 0.60 / 0.68) |
| **CXR TB-pattern abnormality (MedVision CXR lesion model, trained here)** | Shenzhen held-out test, 99 images | Held out (same hospital) | **Accuracy 92.9 %** (95 % CI 86.1–96.5), sensitivity 90.0 %, specificity 95.9 %, F1 0.93, AUROC 0.962 |
| same, external | Montgomery County (USA), 138 images | Yes (never used for training or selection) | **Accuracy 64.5 %** (56.2–72.0), sensitivity 15.5 %, specificity 100 %, AUROC 0.809 — threshold does not transfer; 72.5 % after cross-validated site calibration |
| Previous CXR decision rule (any xrv label ≥ 0.5) | same images | — | Accuracy 47.5 % (Shenzhen test) / 44.9 % (Montgomery): specificity 6 % / 5 % — the cause of the reported ~50 % accuracy |
| CXR lesion localisation (same model) | Shenzhen test, 50 TB images, 191 radiologist lesions | Held out | Lesion sensitivity 63.4 % at 0.52 false regions / image; top region correct in 72 % of TB images; pooled Dice 0.50 (human reader 2 vs reader 1: 0.60) |
| CXR lung segmentation (ChestX-Det PSPNet) | Montgomery County, 138 CXRs with manual lung masks | Yes | Dice 0.868 (95% CI 0.864–0.872); right lung 0.899, left lung 0.833 |
| CXR classifier (xrv DenseNet121 "all") | PneumoniaMNIST test, 624 paediatric CXRs | Yes (paediatric = out-of-domain) | AUROC Consolidation 0.949, Lung Opacity 0.944, Pneumonia 0.716, Infiltration 0.698 |
| CT lung nodule detector (MONAI RetinaNet) | LUNA16 subset0, 89 CTs, 112 nodules | Yes (held out from training; authors' validation fold) | Default 512³ window: CPM 0.818, sensitivity 0.839 at 1.17 FP/scan (score ≥ 0.5); scan level accuracy 0.888 (sens 0.985, spec 0.591). Reduced fallback window: CPM 0.772 |
| Modality recognition (BiomedCLIP zero-shot) | 10 modalities, 1 772 images | Not guaranteed | Macro top-1 0.946; deployed acceptance rule: 0 % false acceptance as CXR, 0.7 % as CT |
| Breast density (MONAI InceptionV3) | 16 bundle sample images | No (sanity check only) | 12/16 correct, all errors between adjacent categories |
| CXR autoencoder OOD gate | Montgomery + PneumoniaMNIST vs 5 MedMNIST modalities | Yes | **Rejected**: AUROC 0.43 (worse than chance) — removed from the app |
| **Single-image brain MRI (MedVision ResNet-34 U-Net, trained here)** | 1 323 held-out slices (Figshare T1-CE tumours, BraTS FLAIR/T1/T1-Gd/T2, IXI normal T1/T2), patients disjoint | Yes (patient split; thresholds from validation) | Tumour presence accuracy **96.9 %** (sens 97.2 %, spec 96.4 %); outline Dice 0.77; tumour type accuracy **97.8 %** (Figshare, 503 slices); 0/392 normal IXI slices called tumour |
| BraTS SegResNet | MSD Task01 BrainTumour, 40 cases | **No** (overlaps BraTS training data) | Dice WT 0.899, TC 0.823, ET 0.787 — reproduces published 0.903 / 0.856 / 0.791 (integration check) |
| Pathology tumour tiles | — | — | Not evaluated (no suitable public 40× lymph-node tile set with labels was used). Observed failure mode: colorectal H&E tiles (out of domain) scored up to 0.96 |

## Chest radiograph models

### Triage and disease-pattern labels (deployed) — `cxr_triage_features.py`, `evaluate_cxr_triage.py`
Why: a study labelled "Normal Lung" by the user was reported as a tuberculosis-pattern abnormality. Root causes,
measured on held-out data:
1. The TB-pattern head was trained on one hospital (Shenzhen). Out of domain it gives confident wrong answers in
   both directions: on the user's "Normal Lung" film it output 0.85 (threshold 0.41) without segmenting any lesion,
   and on the user's "Tuberculosis" film 0.13.
2. The secondary TorchXRayVision thresholds (95th percentile of Shenzhen normals) sit within ~0.02 of the model's
   0.5 operating point: the previous rule ("abnormal if the TB head or any secondary label fires") called **97 %**
   of Montgomery normals and **95 %** of paediatric normals abnormal (specificity 0.03 / 0.05).
3. Any single output crossing its threshold became a disease label, with or without a localised finding.
Preprocessing, modality routing and label mapping were checked and are not the cause (the image is a standard 8-bit
frontal film; the xrv model, run on the same image, reports nothing above threshold).

Fix: a logistic triage over outputs that already run for every film (lesion-head logit, peak lesion-pixel logit,
lesion region present + log area, 18 xrv label logits). Fitted on Shenzhen validation (99) + PneumoniaMNIST train
(4 708), equal dataset weight; regularisation, decision threshold (0.55) and the indeterminate band (normal below
0.42, abnormal at/above 0.85 = the 95 % sensitivity / 95 % specificity points of validation) chosen on Shenzhen +
PneumoniaMNIST **validation** only; tested once.

| Held-out set | n | AUROC | Binary acc / sens / spec | Three-way: correct when decided · indeterminate · missed abnormal · false abnormal | Previous rule acc / spec |
|---|---|---|---|---|---|
| Shenzhen test (internal) | 99 | 0.895 | 79.8 % / 88 % / 71 % | 84.5 % · 15 % · 12 % · 14 % | 67.7 % / 41 % |
| Montgomery (external site) | 138 | 0.890 | 71.7 % / 88 % / 60 % | 85.4 % · 25 % · 10 % · 11 % | 43.5 % / 3 % |
| PneumoniaMNIST test (children) | 624 | 0.922 | 84.9 % / 95 % / 68 % | 92.2 % · 24 % · 3 % · 11 % | 64.4 % / 5 % |

Disease-pattern labels are shown only on films the triage calls abnormal:
* **Tuberculosis pattern** = abnormal AND TB head ≥ its threshold AND no airspace consolidation (with consolidation
  TB is named as a consideration in the explanation). Shenzhen test: sensitivity 48 % (70 % named or considered),
  specificity 98 % (previous: 90 % / 96 %); Montgomery: 0 % (15.5 % considered) / 100 % — the TB head remains the
  limiting component on external data; label rate on paediatric pneumonia films 0 % (0.5 % considered).
* **Airspace consolidation** = abnormal AND xrv Consolidation ≥ 0.502 (Youden on PneumoniaMNIST validation).
  PneumoniaMNIST test: sensitivity 73 %, specificity 96 %; on adult normal films 0–1.3 %; on TB films 22–57 %
  (consolidation is a real component of TB, so the label names the radiographic finding, not a disease).
* Lesion regions are attached to the abnormal finding; on a normal film nothing is reported or outlined.
* Raw xrv label scores are kept in the administrator technical view only.

User's own films (titles are the user's labels, not ground truth): Normal Lung → **normal** (was TB pattern);
Tuberculosis → normal (missed; a known limitation of the TB head on films from other sites); Bacterial Pneumonia,
Corona Virus, Viral Pneumonia, "pneomo" → abnormal with airspace consolidation; Pneumothorax → abnormal, but labelled
airspace consolidation (MedVision has no pneumothorax detector; this label is probably wrong for that film);
No Pneumothorax → indeterminate.

### TB-pattern abnormality + lesion localisation — `train_cxr_lesion.py`, `evaluate_cxr_lesion.py`
Why: the deployed CXR decision rule ("suspected" when any of 18 TorchXRayVision labels reaches its operating
point 0.5) flagged almost every normal adult radiograph (3.0 / 2.3 labels per normal image on Shenzhen /
Montgomery), so image-level accuracy was ~45–47 % (table above). The classifier ranks reasonably but its
thresholds and labels were never validated for a diagnostic decision, and it cannot localise.

* **Data.** NLM Shenzhen set (662 frontal CXRs, 326 normal / 336 TB, one radiograph per subject, no patient
  IDs) with radiologist lesion masks for all TB images (19 lesion types, 1 153 masks; second reader 2 177 masks;
  Yang et al. 2022, PMID 36381384). External: NLM Montgomery County set (138 CXRs, 58 TB), never used for
  training, model selection or threshold choice.
* **Split / leakage control.** Stratified 70/15/15 by image (seed 2026): train 464, validation 99, test 99,
  stored in `data/models/medvision/cxr_lesion_split.json`. Near-duplicate audit (32×32 thumbnail correlation
  > 0.985): **0** cross-split pairs, **0** Shenzhen–Montgomery pairs.
* **Model.** DenseNet121 encoder initialised from TorchXRayVision 'all' + U-Net decoder (8 lesion maps: any
  lesion + 7 groups) + image-level head; 512 px letterboxed input (no lateral cropping), area-interpolated;
  augmentation without left-right flips; 60 epochs, checkpoint with best validation AUROC + Dice.
* **Pre-specified selection on validation only:** temperature 1.632 (NLL), decision threshold 0.411 (Youden's
  J), lesion pixel threshold 0.20 (Dice), minimum region 200 px at 512² (lesion-level F1). Stored in
  `data/models/medvision/cxr_lesion_v1.json` before any test metric was computed (the file was regenerated
  identically on re-runs).

| Image-level TB-pattern | n (TB) | Accuracy (95 % CI) | Sensitivity (95 % CI) | Specificity (95 % CI) | PPV | NPV | F1 | AUROC (95 % CI) | ECE |
|---|---|---|---|---|---|---|---|---|---|
| Shenzhen test (internal) | 99 (50) | **0.929** (0.861–0.965) | 0.900 (0.786–0.957) | 0.959 (0.863–0.989) | 0.957 | 0.904 | 0.928 | 0.962 (0.919–0.994) | 0.097 |
| Montgomery (external) | 138 (58) | **0.645** (0.562–0.720) | **0.155** (0.084–0.269) | 1.000 (0.954–1.000) | 1.000 | 0.620 | 0.269 | 0.809 (0.733–0.880) | 0.287 |
| Montgomery, cross-validated site threshold* | 138 (58) | 0.725 (0.645–0.792) | 0.552 (0.425–0.673) | 0.850 (0.756–0.912) | – | – | 0.628 | – | – |
| Previous rule, Shenzhen test | 99 (50) | 0.475 | 0.880 | 0.061 | – | – | 0.629 | – | – |
| Previous rule, Montgomery | 138 (58) | 0.449 | 1.000 | 0.050 | – | – | 0.604 | – | – |

\* Stratified 5-fold cross-calibration: each Montgomery image is classified with a Youden threshold chosen on the
other four folds (thresholds 0.08–0.17 versus 0.41 from Shenzhen). Reported because WHO guidance on CAD for TB
recommends calibrating thresholds to the local population; **it is not the deployed setting**.

Interpretation: the model clears 80 % accuracy on held-out patients from the training hospital, but **not on
external data** — Montgomery TB radiographs receive much lower probabilities (median 0.18 vs 0.05 for normals;
threshold 0.41), so most are missed at the transferred threshold. Even with site calibration accuracy is 72.5 %.
**The ≥ 80 % target is therefore not met on independent data.** Multi-site training data (and per-site threshold
calibration) are needed before any deployment.

| Lesion localisation, Shenzhen test (50 TB images, 191 reference lesions) | Result |
|---|---|
| Lesion-level sensitivity (≥ 10 % of the lesion inside a predicted region) | 0.634 (121/191) |
| False-positive regions per image (all 99 test images) | 0.52 |
| Top-1 localisation (highest-probability region hits a lesion) | 0.72 (36/50) |
| Pooled Dice vs reader 1 / vs reader 2 | 0.50 / 0.55 |
| **Human baseline:** reader 2 vs reader 1, pooled Dice | 0.60 |
| By group (sensitivity): nodules 0.89 (46), cavity 0.86 (7), consolidation/infiltrate 0.69 (62), calcification 0.42 (12), pleural effusion 0.40 (15), pleural thickening 0.38 (16), fibrotic/linear 0.37 (19) | |

Localisation was not measured on external data (Montgomery has no lesion masks). On two of the user's own AP/PA
DICOM radiographs the image-level head was positive but the lesion head produced no region (maximum lesion
probability 0.02), i.e. localisation also degrades out of domain; the app then states that no region is available.

**Secondary xrv labels recalibrated** to the 95th percentile of each label on 228 normal Shenzhen-train images
(`data/models/medvision/xrv_label_thresholds.json`). False labels per normal image: Shenzhen test 3.02 → 0.61,
**Montgomery 2.31 → 2.41 (no improvement — the recalibration does not transfer)**. Against radiologist lesion
types on Shenzhen test (positives vs 49 normals): Effusion AUROC 0.94 (sens/spec 0.82/0.98 at the new threshold),
Consolidation 0.91 (0.57/0.98), Infiltration 0.91 (0.60/0.98), Lung Opacity 0.89 (0.60/0.96), Fibrosis 0.91
(0.64/0.92), Nodule 0.88 (0.63/0.96), Pleural thickening 0.78 (0.62/0.96). Because of the external result these
labels are presented only as collapsed, exploratory "secondary label scores".

The xrv resize now anti-aliases (it previously sampled every ~15th pixel of a full-resolution radiograph);
TorchXRayVision's own training resizer anti-aliases.

### Lung segmentation — `evaluate_cxr_segmentation.py`
* Data: NLM Montgomery County CXR set (138 images, manual lung masks; Jaeger et al. 2014).
* The model sees a square centre crop resized to 512 px; on average 0.8 % of reference lung lies
  outside that crop and counts as missed.
* Both lungs: mean Dice **0.868** (95% CI 0.864–0.872), median 0.872, minimum 0.792, IoU 0.767.
  Patient-right lung 0.899, patient-left lung 0.833 (the left lung mask tends to exclude the
  retrocardiac region).
* Not measured: heart segmentation, hence the cardiothoracic ratio is unvalidated.

### Classification — `evaluate_cxr_classifier.py`
* Data: PneumoniaMNIST test split (Kermany et al. 2018; Guangzhou paediatric CXRs, ages 1–5;
  234 normal, 390 pneumonia; 224 px). The model was trained on adult datasets.

| Label | AUROC (95% CI) | Sens / Spec at 0.5 (operating point) | Sens / Spec at 0.6 | ECE |
|---|---|---|---|---|
| Consolidation | 0.949 (0.933–0.964) | 0.864 / 0.880 | 0.010 / 1.000 | 0.254 |
| Lung Opacity | 0.944 (0.926–0.960) | 0.990 / 0.577 | 0.941 / 0.774 | 0.136 |
| Pneumonia | 0.716 (0.674–0.758) | 0.108 / 0.979 | 0.044 / 1.000 | 0.534 |
| Infiltration | 0.698 (0.658–0.740) | 0.833 / 0.376 | 0.059 / 0.992 | 0.128 |

Consequences applied in the product:
* The "suspected" display threshold was lowered from 0.6 to the model's operating point (0.5):
  at 0.6 Consolidation sensitivity collapses to 1 %. Scores 0.4–0.5 are shown as indeterminate.
* Scores are presented as uncalibrated (ECE up to 0.53) — never as probabilities.
* The "Pneumonia" label itself is weak on this population; its image-level evidence is labelled low strength.
* Adult CXR performance has **not** been measured by MedVision.

### Out-of-distribution gate (rejected) — `evaluate_cxr_ood.py`
* Threshold = 99th percentile of autoencoder reconstruction MSE on 662 calibration CXRs.
* In-distribution false rejection 0.2 %, but OOD rejection only 17 %: ultrasound 75 %, abdominal CT
  39 %, dermatology 0.3 %, blood microscopy 0 %, fundus 0 %. AUROC (CXR vs non-CXR) **0.43**.
* Decision: the gate gave false reassurance and was removed. CXR inputs are validated by BiomedCLIP.

## Chest CT nodule detection — `evaluate_ct_nodules.py`
* Data: LUNA16 subset0 (89 scans, 112 reference nodules ≥ 3 mm agreed by ≥ 3 of 4 radiologists).
  subset0 equals the bundle's fold-0 validation split (67 nodule scans, none in training) plus 22
  nodule-free scans. Because the authors used this fold for model selection, results may be
  slightly optimistic.
* Protocol: official LUNA16 hit criterion (detection centre within the nodule radius); detections on
  `annotations_excluded.csv` findings are ignored (345 such detections); volumes loaded exactly as
  MedVision loads an upload (RAS canonical) and run through MedVision's adapter.
* Two inference configurations were evaluated (AMP, RTX 4070):

| Sliding window | 0.125 | 0.25 | 0.5 | 1 | 2 | 4 | 8 FP/scan | **CPM** | Sens / FP per scan at score ≥ 0.5 | Peak VRAM | s/scan |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 512×512×192 (bundle default; **MedVision default**) | 0.732 | 0.777 | 0.804 | 0.839 | 0.857 | 0.857 | 0.857 | **0.818** | 0.839 / 1.17 | ≈ 9 GB | 19.5 |
| 256×256×128 (fallback when VRAM is limited) | 0.643 | 0.723 | 0.768 | 0.795 | 0.821 | 0.821 | 0.830 | **0.772** | 0.804 / 1.30 | ≈ 2 GB | 13.0 |

* Decision: the reduced window was first adopted to coexist with the LLM; the evaluation showed it costs
  ~5 CPM points, so MedVision now runs the full window by asking Ollama to yield the GPU (when no LLM job
  is running) and falls back to the reduced window only on CUDA OOM or a busy card. The window used is
  recorded in each analysis (`models[].config.patch`) and the fallback adds a warning.
* Nodule-free scans (22): 0.95 suspected detections per scan with the reduced window.
* Published (authors): COCO mAP 0.852 on the same fold — a different metric, not directly comparable.
* End-to-end check through the API (NIfTI upload of LUNA16 case …889983845): the top detection
  (score 0.995) lies 2.1 mm from the reference nodule centre (reference diameter 8.4 mm, box 9.2 mm).

## Modality recognition — `evaluate_modality.py`
* Top-1 accuracy: CXR 1.00, CT 0.805 (confused mainly with MR), MR 0.825 (confused mainly with PET),
  US 0.974, fundus 1.00,
  dermatology 1.00, blood microscopy 1.00, histopathology 0.86 (confused with microscopy), OCT 1.00,
  mammography 1.00 (16 images).
* Acceptance rule sweep (declared modality accepted if top-1, or top-2 with probability ≥ t):
  plain top-2 (t = 0) falsely accepted 14 % of non-CT images as CT (94 % of mammograms);
  **t = 0.05 (deployed)** gives 0 % false acceptance as CXR and 0.7 % as CT, with true acceptance
  ≥ 0.99 for all modalities except CT (0.93) and MR (0.945).
* Caveat: MedMNIST images are 64–224 px; BiomedCLIP's PubMed training figures may include images
  from these public datasets.

## Single-image brain MRI — `prepare_brain_mri_2d.py`, `train_brain_mri_2d.py`, `evaluate_brain_mri_2d.py`
Why: every MRI was routed to the BraTS model, which needs four co-registered sequences, so single JPEG/PNG slices
(4 of the user's 12 studies) failed. Now four-sequence studies still go to BraTS; anything else goes to a single-image
model (single 3D series: slice by slice, tumour required on ≥ 3 contiguous slices — not separately validated).

* Data (public): Figshare brain tumour set (Cheng et al. 2015, CC BY 4.0; 3 064 contrast-enhanced T1 slices, 233
  patients, radiologist masks, meningioma/glioma/pituitary), MSD Task01 BraTS slices (all four sequences, three
  planes, with and without tumour core), IXI normal brains (T1 and T2, first ~170 subjects of each archive,
  CC BY-SA 3.0). 8 621 slices, split 70/15/15 **by patient**.
* Model: ResNet-34 encoder (ImageNet init, timm) + U-Net decoder + 4-class head; 30 epochs; epoch chosen on
  validation. Pixel threshold 0.45 (validation Dice), presence threshold 0.58 (validation balanced accuracy).
* Held-out test (1 323 slices): presence accuracy 96.9 % (sensitivity 97.2 %, specificity 96.4 %); tumour outline
  pooled Dice 0.77; tumour-type accuracy 97.8 % (95 % CI 96.1–98.8) on Figshare (confusion mostly glioma → meningioma,
  6/187). By source: Figshare tumours 100 % detected; BraTS tumour slices 92.4 % (FLAIR 97 %, T1-Gd 99 %, T2 93 %,
  **non-contrast T1 80 %**); normal IXI T1 and T2: 0 / 392 called tumour; **tumour-free BraTS slices from tumour
  patients: 13.6 % called tumour**.
* Limits: tumour types outside the three classes (metastasis, lymphoma, abscess …) were not in training and would be
  misnamed; no public normal contrast-enhanced T1 slices were available, so specificity on that sequence is not
  measured; IXI normals come from three London hospitals; one slice cannot exclude a tumour elsewhere.
* User's own MRI uploads (near-duplicate check against all 8 621 cache slices): "Giloma" is an exact copy of a Figshare
  **training** slice (its correct result is not a test); "Pituitary" is an exact copy of a Figshare **test** slice;
  "Meningioma" (max similarity 0.82) and "No Tumor" (0.75) are not in the data. Results: Meningioma → meningioma,
  Pituitary → pituitary tumour, Giloma → glioma (seen in training), No Tumor → no tumour; outlines visually on the
  lesions.

## Brain MRI tumour segmentation — `evaluate_brats.py`
* Data: 40 randomly sampled (seed 0) MSD Task01 BrainTumour cases, run through MedVision's adapter
  (canonical RAS loading, MSD channels re-ordered to the model's T1c/T1/T2/FLAIR, nonzero normalisation).
* Dice mean (95% CI): WT **0.899** (0.867–0.920), TC **0.823** (0.751–0.876), ET **0.787** (0.720–0.837);
  medians 0.920 / 0.881 / 0.833. Whole-tumour volume mean absolute error 8.5 mL. 0.5 s per case on GPU.
* These closely reproduce the published validation Dice (0.903 / 0.856 / 0.791), confirming the
  integration. Because MSD Task01 derives from the BraTS cohorts used for training, this is **not**
  an estimate of performance on new patients.

## Breast density — sanity check only
16 sample images shipped with the bundle (4 per BI-RADS category, possibly training images): 12/16
correct; confusion only between adjacent categories (A↔B, B↔C). The check exposed a real
preprocessing bug (torchvision's Inception input transform is only enabled for `pretrained=True`
builds) which reduced accuracy to 2/16; it is fixed and guarded by a regression test.

## Chest CT, scan level
`evaluate_ct_nodules.py --patch 512 512 192` re-run on 2026-11-09 (FROC reproduced exactly: CPM 0.818) now also
answers "does this scan contain a ≥ 3 mm reference nodule?" with "any non-excluded detection ≥ 0.5":
**accuracy 0.888, sensitivity 0.985 (66/67), specificity 0.591 (13/22)**, AUROC of the maximum detection score
0.976. The 22 nodule-free scans make the specificity estimate imprecise; false-positive candidates are the main
weakness (1.17 per scan at 0.5).

## Ask Medical AI latency (2026-11-09)
Measured end to end through the API (`POST /api/ask`, poll until complete), same study ("Chest X-Ray 2", current
analysis reused, no re-analysis), same three questions, RTX 4070 with the LLM resident. Stage timings of the
baseline were measured in-process with timing wrappers.

| | First text visible | Complete answer |
|---|---|---|
| Before (non-streamed; every question) | 14.9 / 15.3 / 19.2 s | 14.9 / 15.3 / 19.2 s |
| After, first question, all caches empty | 4.9 s | 8.9 s |
| After, follow-up questions | 1.1 / 1.0 s | 4.9 / 4.9 s |
| After, new conversation, warm caches | 0.6 / 1.1 / 1.0 s | 4.2 / 5.4 / 5.1 s |

Baseline per-question breakdown: live PubMed search 3.0–8.0 s + fetch 1.0–4.2 s, embedding-model load 3.9 s
(repeated in every forked worker job), LLM 5.0–6.0 s (not streamed), verification < 0.5 s; image evidence ~0 s
(the image is never re-analysed). Root causes fixed: in-process LLM worker with the embedder pre-loaded and the LLM
pre-warmed; PubMed responses cached (7 days) and the three searches run concurrently; the live search on a study's
findings runs once per analysis (prefetched in the background when the analysis completes) and questions are
answered from the local evidence index when it holds enough relevant sources; LLM output streamed to the page
(polled every 0.6 s). Answer quality controls are unchanged (same evidence verification, citations and dose stripping).

## Software tests
`backend/tests` — 61 tests (all passing, 2026-11-10): study editing keeps images, analyses and DICOM metadata; a corrected modality makes earlier analyses non-current; labelled regions are genuine and clinically named; reports/treatment follow the selected study; image-quality report; no lesion outside the outlined lungs; round 3: shared per-study analysis reuse, single-image MRI routing
without BraTS sequences, triage bands, non-diagnostic description filter, inconclusive treatment, CXR end-to-end with
triage-gated labels / structures / observations, technical details for administrators only; plus (earlier): clinical wording never exposes component names or scores, assistant intent routing, report finalisation only after clinician review (final report from confirmed findings only), legacy analyses derive abnormalities from their genuine localisations, PubMed response cache, diagnosis view (only genuine regions, primary first, no-abnormality
statement), result hidden until an analysis completes, single-region overlays, finding-driven treatment (no free-text
topics, "No abnormality detected by the current model"), comparison comparability rules, letterbox geometry and lesion
grouping, cited explanations for every lesion type, plus DICOM/NIfTI/raster decoding and de-identification, RAS geometry,
rendering orientation, encryption/tamper detection, secure deletion, access control and roles,
CSRF origin check, retention, evidence typing, citation verification, dose stripping, retrieval,
PDF/DOCX export, live PubMed, and end-to-end inference (CXR, CT gate, modality refusal,
pathology tiling, density regression, registration).
