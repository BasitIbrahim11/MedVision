# Evaluation

Every number in this document was produced by a script in `scripts/` on public data and is stored,
with its environment and per-case results, in `data/evaluations/*.json`. Nothing here is a clinical
validation: the datasets are retrospective, public and small, and several differ from intended use.
Published figures from model authors are listed separately in [MODEL_CARDS.md](MODEL_CARDS.md).

Hardware: NVIDIA RTX 4070 12 GB, PyTorch 2.11 + CUDA 12.8, Ubuntu (see `environment` in each JSON).

## Summary

| Component | Dataset (n) | Independent of training data? | Key result |
|---|---|---|---|
| **CXR disease findings v2 (deployed 2026-11-16): NIH-trained DenseNet-121 + PadChest DenseNet-121, chosen per category on validation** | NIH ChestX-ray14 official test split (archives 001-006), 10 402 films | Yes (patient split; validation patients held out from training) | Reported: **pneumothorax AUROC 0.703** (sens 43 % / spec 81 %, newly reportable), **pleural effusion 0.759** (70 % / 69 %), pulmonary oedema 0.722 (32 % / 86 %), cardiomegaly 0.802 (17 % / 98 %); not reported: consolidation 0.655, atelectasis 0.655, nodule/mass 0.618. Same films, v1 (PadChest only): 0.653 / 0.721 / 0.748 / 0.802 / 0.596 / 0.625 / 0.613. Disease reported on 2.0 % (Shenzhen) / 3.8 % (Montgomery) / 12.4 % (paediatric) of external normal films and on 39 % of NIH "No Finding" films. Deployed path vs evaluation: 99.2 % identical decisions |
| CXR disease findings v1 (2026-11-14; replaced by v2; xrv PadChest DenseNet121, not trained on NIH; archives 001-003 test subset) | NIH ChestX-ray14 official test split, 4 068 films | Yes (model never saw NIH; thresholds from NIH validation) | Reported: pleural effusion AUROC **0.712** (sens 61 % / spec 70 %), pulmonary oedema **0.780** (28 % / 90 %), cardiomegaly **0.815** (34 % / 95 %); consolidation 0.578, pneumothorax 0.647, atelectasis 0.631, nodule/mass 0.588 → not reported ("not assessed"); 0 % disease reports on external normal films |
| **CXR triage normal / indeterminate / abnormal (deployed decision layer, 2026-11-09)** | Shenzhen test 99, Montgomery 138, PneumoniaMNIST test 624 | Yes (fitted on Shenzhen val + PneumoniaMNIST train; cut-offs chosen on validation) | Accuracy when decided **84.5 % / 85.4 % / 92.2 %**, indeterminate 15 / 25 / 24 %; binary accuracy 79.8 / 71.7 / 84.9 % vs **67.7 / 43.5 / 64.4 %** for the previous rule (specificity 0.41 / 0.03 / 0.05 → 0.71 / 0.60 / 0.68) |
| **CXR TB-pattern abnormality (MedVision CXR lesion model, trained here)** | Shenzhen held-out test, 99 images | Held out (same hospital) | **Accuracy 92.9 %** (95 % CI 86.1–96.5), sensitivity 90.0 %, specificity 95.9 %, F1 0.93, AUROC 0.962 |
| same, external | Montgomery County (USA), 138 images | Yes (never used for training or selection) | **Accuracy 64.5 %** (56.2–72.0), sensitivity 15.5 %, specificity 100 %, AUROC 0.809 — threshold does not transfer; 72.5 % after cross-validated site calibration |
| Previous CXR decision rule (any xrv label ≥ 0.5) | same images | — | Accuracy 47.5 % (Shenzhen test) / 44.9 % (Montgomery): specificity 6 % / 5 % — the cause of the reported ~50 % accuracy |
| CXR lesion localisation (same model) | Shenzhen test, 50 TB images, 191 radiologist lesions | Held out | Lesion sensitivity 63.4 % at 0.52 false regions / image; top region correct in 72 % of TB images; pooled Dice 0.50 (human reader 2 vs reader 1: 0.60) |
| CXR lung segmentation (ChestX-Det PSPNet) | Montgomery County, 138 CXRs with manual lung masks | Yes | Dice 0.868 (95% CI 0.864–0.872); right lung 0.899, left lung 0.833 |
| CXR classifier (xrv DenseNet121 "all") | PneumoniaMNIST test, 624 paediatric CXRs | Yes (paediatric = out-of-domain) | AUROC Consolidation 0.949, Lung Opacity 0.944, Pneumonia 0.716, Infiltration 0.698 |
| CT lung nodule detector (MONAI RetinaNet) | LUNA16 subset0, 89 CTs, 112 nodules | Yes (held out from training; authors' validation fold) | Default 512³ window: CPM 0.818, sensitivity 0.839 at 1.17 FP/scan (score ≥ 0.5); scan level accuracy 0.888 (sens 0.985, spec 0.591). Reduced fallback window: CPM 0.772 |
| Modality recognition (BiomedCLIP zero-shot) | 10 modalities, 1 772 images | Not guaranteed | Macro top-1 0.946; deployed acceptance rule: 0 % false acceptance as CXR, 0.7 % as CT |
| **Mammography breast-mass outline (MedVision ConvNeXt-T U-Net, round 11)** — `train_specialist.py`, `select_mammography_regions.py` | CBIS-DDSM official test, patient-disjoint part: 587 mammograms (321 with a mass) | Yes (patients with any training image excluded — the official mass/calcification splits share 25 patients; cut-off chosen on 169 validation mammograms) | At the deployed region cut-off: **59.8 % of masses outlined**, a false mass region on **24.8 %** of mass-free mammograms (which contain calcifications), 59 % of drawn regions on the radiologist outline. **Calcification clusters not reported** (44 % found, 19 % false; rule J ≥ 0.30 not met). Normal screening mammograms: not measured |
| Breast density (MONAI InceptionV3) | 16 bundle sample images | No (sanity check only) | 12/16 correct, all errors between adjacent categories |
| CXR autoencoder OOD gate | Montgomery + PneumoniaMNIST vs 5 MedMNIST modalities | Yes | **Rejected**: AUROC 0.43 (worse than chance) — removed from the app |
| **Single-image brain MRI (MedVision ResNet-34 U-Net, trained here)** | 1 323 held-out slices (Figshare T1-CE tumours, BraTS FLAIR/T1/T1-Gd/T2, IXI normal T1/T2), patients disjoint | Yes (patient split; thresholds from validation) | Tumour presence accuracy **96.9 %** (sens 97.2 %, spec 96.4 %); outline Dice 0.77; tumour type accuracy **97.8 %** (Figshare, 503 slices); 0/392 normal IXI slices called tumour |
| BraTS SegResNet | MSD Task01 BrainTumour, 40 cases | **No** (overlaps BraTS training data) | Dice WT 0.899, TC 0.823, ET 0.787 — reproduces published 0.903 / 0.856 / 0.791 (integration check) |
| **Malaria cell (MedVision ConvNeXt-T, round 10)** | NIH/NLM malaria cells, 4 157 test cells from 31 held-out patients | Yes (patient split) | Accuracy **97.4 %** (96.9–97.8), sensitivity 97.2 %, specificity 97.5 %, AUROC 0.997; 93 % decided, 99.2 % correct when decided |
| **Blood cell type v2 (two laboratories)** | BloodMNIST test 3 421; Chula-WBC held-out 932 | Held out (image-level; no patient ids) | BloodMNIST **99.2 %**; Chula held-out **97.4 %** (balanced 87.4 %). v1 (BloodMNIST only) on Chula as an external lab: **60.3 %** — the cross-laboratory gap; a third lab is unmeasured |
| Blood film cell detector (Faster R-CNN) | BCCD official test, 72 images | Held out (no patient ids) | mAP@0.5 **0.928**; white cells recall 100 % / precision 94.7 %; red-cell count MAE 3.1 per image |
| **Polyp segmentation** | Kvasir-SEG official test, 120 | Held out (no patient ids) | Dice **0.894** (0.866–0.918), IoU 0.831, all polyps found |
| **GI endoscopy classifier (13 classes)** | HyperKvasir split, 1 063 | Held out by image only (frames of one procedure can span splits) | Accuracy **94.5 %**, balanced 90.7 %, macro AUROC 0.993; abnormal vs normal sens 94.6 % / spec 97.5 % |
| **Dermoscopy classifier (7 classes)** | Official ISIC 2018 Task 3 test, 1 512 | Yes (separate lesions; split by lesion for training) | Accuracy **84.7 %**, balanced 76.1 %, macro AUROC 0.946; malignant vs benign sens 76.2 % / spec 93.9 %, AUROC 0.923 |
| Skin lesion segmentation | HAM10000, 1 502 images of held-out lesions | Yes (lesion split) | Dice **0.947** (0.943–0.951), IoU 0.908 |
| **Retinal OCT (CNV / DME / drusen / normal)** | Official Kermany test, 1 000 | Yes (no test patient in training) | Accuracy **97.6 %**, macro AUROC 0.999; CNV sens 96.8 %, DME 100 %, drusen 94.8 %, normal 98.8 % |
| **Breast histopathology** | BreakHis, 1 198 images of held-out patients | Yes (patient split, 82 patients) | **Benign vs malignant: accuracy 86.8 %, sens 85.1 %, spec 94.8 %, AUROC 0.952** (reported level). 8 histological types: accuracy 44 % → types are not reported |
| **Lung / colon histopathology** | LC25000, 754 images in held-out augmentation groups | Approximately (groups recovered by clustering; ≈4.5 % of test images may still have a copy in training) | Accuracy **97.4 %**, macro AUROC 0.995 |
| **Breast ultrasound (normal / benign / malignant)** | BUSI, 118 | Held out by image (no patient ids) | Accuracy **85.6 %** (78.8–91.5), balanced 87.1 %; malignant sens 75 % / spec 94 %; mass vs normal AUROC 0.995 |
| Breast ultrasound mass outline | BUSI, 98 masses | as above | Dice **0.829** (0.787–0.869), 98 % of masses found |
| **Chest finding localiser (ChestX-Det)** | Official ChestX-Det test, 553 radiographs | Yes (official split) | Lesions found (any overlap) / Dice on lesion films: consolidation 97 % / 0.63, effusion 99 % / 0.55, atelectasis 77 % / 0.39, nodule/mass 57 % / 0.27, cardiomegaly 91 % / 0.71, **pneumothorax 0 %** (never outlined → no overlay); false regions on lesion-free films 25–67 % (outlines are drawn only for findings the classifier reported) |
| **Disease region highlighting, end to end (round 11)** — `evaluate_localization_api.py` | Kvasir-SEG official test 120; ChestX-Det official test 553 | Yes (official test splits; CBIS-DDSM: patient-disjoint part, 587) | Measured on the overlay PNGs the viewer draws, after upload → analysis → `/regions` → `/overlay`: polyps Dice **0.896** (median 0.947), 94 % of drawn regions on the expert outline, every polyp image highlighted; CXR effusion 82 % of regions on the radiologist outline, Dice 0.58; cardiomegaly 84 %, Dice 0.87; generic "lung abnormality" regions 74 % on some radiologist outline but extent poor (Dice 0.15); breast masses 58 % of regions on the radiologist outline, Dice 0.66 where drawn; consolidation, atelectasis, nodule/mass, pneumothorax and mammographic calcifications are never drawn (not reported or no validated overlay) |
| PET uptake measurements (round 11) | AutoPET-RG-Lym, 2 whole-body FDG PET volumes | n/a (no model) | Image-processing only: tracer outline, highest-uptake focus (50 %-of-peak isocontour), peak-to-background ratio. Both hottest foci lay in the lower body third near the midline (bladder-like, 38 and 191 mL). No SUV from NIfTI. SUVbw formula checked against a hand-computed header (70 kg, 370 MBq, 60 min, F-18) and six incomplete-header cases; **not tested on a real calibrated PET DICOM** (none available locally) |
| **Disease-level decision for uncertain types (round 12)** — `select_disease_level.py` | Images each classifier abstains on: HyperKvasir test, LC25000 test, Kermany OCT test (abstained subsets 81 / 25 / 41) | Yes (cut-offs chosen on validation; rule "test precision ≥ 0.90" fixed beforehand) | When the class is uncertain but the abnormal classes together reach the cut-off, the image is reported as abnormal with the candidate diseases named ("type not confirmed"): endoscopy cut-off 0.87, **96 % precision** (24/25); lung/colon histology 0.50, **100 %** (20/20); retinal OCT 0.53, **90.6 %** (29/32). Not used: skin (normal side NPV 89 %), blood-cell type (86 %), malaria and breast ultrasound (no cut-off reached the validation target). Through the API on 30 oesophagitis / Barrett's test images: 14 abnormal, 5 "type not confirmed" (were indeterminate), 6 indeterminate, 5 missed |
| **PET lesion outlines in 3D (round 12)** — `train_specialist.py pet_lesion_segment_v2`, `evaluate_pet_lesions.py` | autoPET-III-Lite FDG PET (PET only), 42 test patients / 722 expert lesions (23 of them never scored before) | Yes (patient hash split) | Region precision **0.73**, false regions **2.4 / scan**, lesion found on **83 %** of scans, lesion sensitivity **33 %** (54 % for lesions ≥ 1 mL), median Dice per scan 0.53. Passed the pre-specified rule (precision ≥ 0.50, ≥ 70 % of scans) → deployed. v1 failed it (precision 0.38, 18 false regions / scan). Tumour-free scans not tested |
| Red-cell routing fix (round 12) | NIH malaria cells, 20 test-patient cells uploaded with specimen "Red blood cells" (as in the user's library) | Yes (patient split) | Before: routed to the white-cell typing model (called "basophil" / "erythroblast", indeterminate). After: all 20 reach the malaria model — 9/10 infected found, 8/10 uninfected normal, 3 indeterminate, 0 wrong |
| Pathology tumour tiles | — | — | Not evaluated (no suitable public 40× lymph-node tile set with labels was used). Observed failure mode: colorectal H&E tiles (out of domain) scored up to 0.96 |

## Chest radiograph models

### Disease-specific findings v2 (deployed 2026-11-16) — `train_cxr_disease.py`, `select_cxr_disease.py`

**Why v1 failed.** v1 used TorchXRayVision models that never saw NIH, so NIH could serve as its test set. Their NIH test
AUROCs for consolidation / pneumonia, pneumothorax, atelectasis and nodule / mass were 0.58-0.65, so those findings were
never reported and most abnormal films were labelled only "abnormal chest radiograph". This is a cross-dataset
generalisation gap, not a preprocessing fault: the scores are identical with TorchXRayVision's own preprocessing, and
even CheXpert- and MIMIC-trained models scored cardiomegaly 0.58-0.65 on NIH.

**What v2 does.** A DenseNet-121 (320 px, deployed TorchXRayVision preprocessing) was trained on the official NIH
train_val list of archives 001-006 (40 128 films; archives 007-012 could not be downloaded in time), initialised from
the NIH-independent MIMIC-CXR weights. 10 % of train_val patients were held out for validation (epoch selection,
thresholds). On the same validation patients the NIH-trained model and the v1 PadChest model were compared per category;
validation chose the NIH-trained model for six categories and PadChest for cardiomegaly. Thresholds are the maximum-F1
point at validation specificity >= 0.85; the reporting bar stayed at test AUROC >= 0.70. A first, sensitivity-first
operating point (validation sensitivity >= 0.70) was rejected before deployment: it reported a disease on 54 % of NIH
"No Finding" test films (`cxr_disease_v2_nih.json` keeps that run).

| Category | Model (validation choice) | Validation AUROC | **Test AUROC** (95 % CI) | Sensitivity | Specificity | PPV | Reported |
|---|---|---|---|---|---|---|---|
| Consolidation / pneumonia | NIH-trained | 0.755 | 0.654 (0.638-0.672) | 73.8 % | 50.5 % | 13.9 % | no (not assessed) |
| Pneumothorax | NIH-trained | 0.720 | 0.703 (0.686-0.719) | 43.4 % | 81.5 % | 19.4 % | yes |
| Pleural effusion | NIH-trained | 0.851 | 0.758 (0.746-0.770) | 69.9 % | 68.9 % | 30.9 % | yes |
| Pulmonary oedema | NIH-trained | 0.845 | 0.722 (0.701-0.741) | 32.3 % | 85.9 % | 8.4 % | yes |
| Atelectasis | NIH-trained | 0.727 | 0.654 (0.637-0.671) | 47.2 % | 73.4 % | 20.1 % | no (not assessed) |
| Cardiomegaly | PadChest | 0.786 | 0.802 (0.787-0.819) | 17.4 % | 98.0 % | 35.2 % | yes |
| Nodule / mass | NIH-trained | 0.663 | 0.618 (0.601-0.636) | 39.4 % | 74.8 % | 16.4 % | no (not assessed) |

The test AUROCs are 0.08-0.10 below validation for most categories: the official NIH test split consists largely of
follow-up films of chronically ill patients, and NIH labels are NLP-mined. The 80 % target is met only by cardiomegaly
(AUROC 0.80); the reported categories have modest sensitivity, so a negative result never excludes disease. The ChestX-Det
localiser outlines reported effusion (99 % of radiologist lesions found, Dice 0.55) and cardiomegaly; pneumothorax is
reported without a region. Pipeline consistency: the deployed path (original PNG -> `cxr.prepare` -> `cxr_disease.assess`)
and the evaluation agree on 99.2 % of decisions on 298 test films (`cxr_disease_v2_pipeline_consistency.json`).

### Disease-specific findings v1 (2026-11-14, replaced by v2) — `evaluate_cxr_diseases.py`, `verify_cxr_pipeline_consistency.py`
Why: the previous layer reported only normal / indeterminate / abnormal plus a TB-pattern label and an airspace
consolidation rule; per-label classifier scores were hidden because, uncalibrated, they fired on almost every film.
Requirement: genuine disease-specific findings, without renaming generic outputs into disease names.

Protocol (fixed before the test run):
* Data: NIH ChestX-ray14 images of archives 001–003 (20931 validation + 4068 test images), the
  **official patient-level split** (validation = `train_val_list`, test = `test_list`; no shared patients).
* Candidates: TorchXRayVision DenseNet121 models **not trained on NIH** (CheXpert, MIMIC-CXR CheXpert labels,
  MIMIC-CXR NegBio labels, PadChest) and their ensembles; selected by mean validation AUROC → **PadChest model**
  (0.747; best ensemble 0.733).
* Category score = highest output among the category's labels; threshold per category = maximum F1 with
  specificity ≥ 90 % on validation. A category is reported only if its **test AUROC ≥ 0.70**.
* Gating with the triage chosen on validation: independent reporting (validation F1 0.249 vs 0.243 gated; 2 % of
  Shenzhen validation normal films with any disease reported).
* Overlays: a category gets an image outline only if its outline reaches IoU ≥ 0.1 with the NIH expert box in
  ≥ 50 % of boxed cases (n ≥ 10).

| Category | Test positives | Test AUROC (95 % CI) | First-visit films AUROC (post hoc) | NIH-trained reference AUROC (not independent) | Decision | Outline hit rate |
|---|---|---|---|---|---|---|
| Consolidation / pneumonia | 345 | 0.578 (0.547–0.607) | 0.746 | 0.651 | not reported (AUROC < 0.70) → "not assessed" | 10 % (n=20) |
| Pneumothorax | 303 | 0.647 (0.614–0.681) | — (too few positives) | 0.636 | not reported (AUROC < 0.70) → "not assessed" | 0 % (n=10) |
| Pleural effusion | 587 | 0.712 (0.694–0.735) | 0.885 | 0.769 | **reported** — sens 61 % (57 %–65 %), spec 70 %, precision 26 %, F1 0.36 | 9 % (n=11) |
| Pulmonary oedema | 121 | 0.780 (0.744–0.812) | — (too few positives) | 0.751 | **reported** — sens 28 % (20 %–36 %), spec 90 %, precision 8 %, F1 0.13 | — (no NIH boxes) |
| Atelectasis | 465 | 0.631 (0.607–0.654) | 0.710 | 0.677 | not reported (AUROC < 0.70) → "not assessed" | 0 % (n=30) |
| Cardiomegaly | 378 | 0.815 (0.794–0.835) | 0.875 | 0.876 | **reported** — sens 34 % (29 %–39 %), spec 95 %, precision 39 %, F1 0.36 | 100 % (n=40) |
| Nodule / mass | 330 | 0.588 (0.553–0.619) | 0.479 | 0.613 | not reported (AUROC < 0.70) → "not assessed" | 12 % (n=16) |

* **Why the test numbers are low:** the official test split consists mostly of late follow-up films of chronically
  ill patients (median follow-up number 14 vs 2 in validation), where report-mined labels are noisiest. The NIH-trained
  reference model drops in the same way (effusion 0.856 validation → 0.769 test). On first-visit test films the
  selected model reaches effusion 0.885 and cardiomegaly 0.875. The reporting rule
  was not changed after seeing the test results.
* **False positives:** pleural effusion is flagged on 30 % of NIH test films without an effusion label (many of them
  have other findings; label noise is likely but unquantified). No disease was reported on any normal film of the
  Shenzhen test, Montgomery or paediatric pneumonia test sets (0 %).
* **Overall normal vs abnormal on NIH test** (target findings vs "No Finding"): sensitivity when decided
  93 %, specificity 28 %, indeterminate
  10 %: most NIH "No Finding" films of these follow-up patients are called abnormal.
* **Localisation:** only the PSPNet heart outline matches the expert boxes (cardiomegaly: hit rate 100 %, mean IoU
  0.52). Lesion-model regions do not mark effusion, pneumothorax, atelectasis,
  consolidation or nodules (hit rates 0–12.5 %), so those findings are stated with their anatomical compartment and
  no outline.
* **TB-pattern label:** fires on 4 % of NIH "No Finding" test
  films, 2 % / 50 %
  of Shenzhen normal / TB films and 0 % of Montgomery TB films. The triage's pneumonia-pattern rule fails on NIH
  (specificity 42 % against
  consolidation / pneumonia labels), so the "Airspace consolidation" finding was withdrawn; the rule now only keeps
  the TB label off consolidation films.
* **Integration check:** the deployed pipeline (single image, full precision) reproduced the evaluated decisions on
  100 % of 200 random NIH test films (overall assessment and every category).
* **Labelled films through the running application (browser e2e):** first PA test film (sorted by name) per
  label: effusion → pleural effusion; pneumothorax → pleural effusion (pneumothorax not assessed); consolidation →
  pleural effusion; nodule → abnormal without specific disease; cardiomegaly, atelectasis, oedema → normal; two
  "No Finding" films → normal, and pleural effusion + cardiomegaly (that film shows a cardiac device and a large
  heart: the NIH label is doubtful). A sample of 9 films is anecdotal; the table above is the measurement.

### Triage and disease-pattern labels (deployed 2026-11-09; consolidation label withdrawn 2026-11-14) — `cxr_triage_features.py`, `evaluate_cxr_triage.py`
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
* **Airspace consolidation** (withdrawn as a finding on 2026-11-14 after the NIH evaluation; still keeps the TB label off consolidation films) = abnormal AND xrv Consolidation ≥ 0.502 (Youden on PneumoniaMNIST validation).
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

## Specialist modality models (round 10) — `train_specialist.py`, `specialist_data.py`

One protocol for every model (`scripts/train_specialist.py`): training on the training split only; epoch,
softmax temperature (NLL), abstention threshold (largest top-probability cut-off that keeps >= 90 % of validation
images decided), segmentation pixel thresholds and detection score thresholds chosen on validation only; the test
split (and any external set) evaluated once with the deployed inference code (`app/ai/specialist.py`). Split rules,
provenance and per-class metrics (sensitivity, specificity, precision, recall, F1, AUROC, false-positive /
false-negative rates, confusion matrix, bootstrap CIs) are in each `data/evaluations/<model>.json`; headline results
are in the summary table above and in MODEL_CARDS.md.

Findings that changed what is reported:

* **Breast histopathology types are not reported.** Across patients the eight BreakHis types reached only 44 %
  accuracy (balanced 29 %, macro AUROC 0.61), while benign vs malignant from the same model reached AUROC 0.952. The
  model therefore reports the group (benign / malignant pattern) with a group abstention threshold chosen on
  validation (`--groups-only`, inference only).
* **White-cell typing does not transfer across laboratories by itself.** BloodMNIST-only training gave 99.5 % in-lab
  but 60.3 % on Chula-WBC (another hospital, microscope and stain); training on both labs (v2) gives 97.4 % on held-out
  Chula cells. The user's BCCD-style smear images are a third laboratory: on the four library samples the correct cell
  type was the top candidate in 3 of 4 (2 reported as indeterminate), one neutrophil was called an eosinophil.
* **LC25000 leakage control.** The dataset holds 20 augmented copies of each original without a mapping; copies were
  regrouped by clustering rotation/flip-invariant features (group sizes median 17.5, ideal 20) and split by group. A
  nearest-neighbour check found ≈4.5 % of test images still close to a training image (`residual_leakage_check`).
* **Library images inside public datasets.** Perceptual hashes on the exact model preprocessing show that many of the
  user's library images are themselves in the training data (all 8 BreakHis images, 2 of 5 LC25000 images, both
  malaria cells, the drusen OCT scan, all 3 breast-ultrasound images): correct results on them are not evidence of
  accuracy. The held-out test sets above are.
* **Out-of-scope inputs are named wrongly or left indeterminate.** OCT scans of conditions the model does not know
  (AMD, CSR, macular hole, diabetic retinopathy from other devices) were reported as indeterminate or as the nearest
  known class; the capability matrix and model cards state the supported classes.

### Inference performance and GPU memory (RTX 4070, measured 2026-11-15 on library images)

Cold = first use in a process (what the previous fork-per-job vision worker paid for every analysis), warm = models
cached in the in-process worker, after release = models parked in CPU RAM by the idle thread and moved back.

| Workflow | Cold | Warm (median of 5) | After idle release | VRAM while loaded → after release |
|---|---|---|---|---|
| Malaria cell | 1 842 ms | 11 ms | 42 ms | 116 MB → 9 MB |
| Blood film (detector + cell type) | 2 679 ms | 42 ms | 148 ms | 287 MB → 9 MB |
| Dermoscopy (classifier + outline) | 2 216 ms | 111 ms | 125 ms | 240 MB → 9 MB |
| Endoscopy (classifier + polyp outline) | 3 313 ms | 23 ms | 82 ms | 240 MB → 9 MB |
| Breast histopathology | 2 457 ms | 18 ms | 152 ms | 116 MB → 9 MB |
| Retinal OCT | 2 264 ms | 12 ms | 145 ms | 116 MB → 9 MB |
| Breast ultrasound (classifier + outline) | 3 123 ms | 26 ms | 393 ms | 240 MB → 9 MB |

End to end (isolated stack, 45 library copies, every study routed to its own workflow): "Run Disease Diagnosis" for
all 45 took 30 s (0.67 s per study including modality validation, quality report and storage); the following "Run All
Analyses" reused 44 current analyses in 2 s (the PET study has no workflow and was skipped with its reason).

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

## Disease region highlighting through the API (round 11) — `evaluate_localization_api.py`
Every official test image is uploaded through the real API (isolated test-mode app), analysed by the deployed
pipeline, and every region returned by `GET /api/analyses/{id}/regions` is fetched exactly as the viewer draws it
(`/overlay?value=<mask_value>`, RGBA PNG in display space) and compared with the expert outline of the same finding
type resized to that display space. One measurement therefore covers routing, preprocessing, inference, the transform
back to the original frame, storage and rendering. Results: `data/evaluations/localization_api_chestx_kvasir.json`,
`localization_api_cbis.json`. "Images … → highlighted" counts images where a region of that type is drawn at all; the
overlap requirement is in the "on expert outline" column (for masses: 59.8 % of mass images have a drawn region on the
mass, see the mammography section).

| Finding type | Regions drawn | On expert outline | Images with expert outline → highlighted | Dice / IoU where drawn |
|---|---|---|---|---|
| Polyp (Kvasir-SEG, 120) | 135 | 127 (94 %) | 120 → 120 (100 %) | **0.896** / 0.835 |
| Pleural effusion (ChestX-Det, 553) | 265 | 218 (82 %) | 256 → 141 (55 %) | 0.58 / 0.44 |
| Cardiomegaly | 19 | 16 (84 %) | 70 → 16 (23 %) | **0.87** / 0.78 |
| Generic lung abnormality (scored against any of the 13 outlined types) | 194 | 143 (74 %) | 489 → 91 (19 %) | 0.15 / 0.09 |
| Consolidation, atelectasis, nodule/mass, pneumothorax | 0 | — | 293 / 48 / 101 / 35 → 0 | not drawn |
| Breast mass (CBIS-DDSM test, patient-disjoint, 587) | 332 | 194 (58 %) | 321 → 222 drawn (69 %) | **0.66** (median 0.79) / 0.55 |
| Calcification cluster | 0 | — | 270 → 0 | not drawn (not reported) |

Reading: where MedVision draws a polyp, effusion or enlarged heart it is on the right place; a drawn breast mass is on
the radiologist's mass 58 % of the time (and then fits it well, Dice 0.66), so mass regions are candidates for review; the generic CXR
lesion regions point at the right area three times in four but their extent does not match ChestX-Det outlines
(trained on Shenzhen TB outlines). Findings without a validated localiser are never drawn (they say "No single region
could be outlined"). An indeterminate radiograph now labels its areas "Area of possible abnormality (n)" instead of
repeating the whole-image verdict. Limitation: the chest run was made before that renaming (labels were scored by
type, not wording, so the numbers are unaffected).

## PET lesions (round 12) — `fetch_autopet3_lite.py`, `train_specialist.py pet_lesion_segment_v2`, `evaluate_pet_lesions.py`
Data: autoPET-III FDG PET/CT training data (Gatidis S et al. Sci Data 2022;9:601; TCIA FDG-PET-CT-Lesions, CC BY-NC
4.0) through the unchanged HuggingFace re-packaging YongchengYAO/autoPET-III-Lite, read member by member over HTTP
range requests (HuggingFace throttled to ~35 kB/s): 232 of 240 seeded FDG patients, one study per patient, expert
tumour masks (lymphoma, melanoma, lung cancer). This subset contains only studies with tumour. Patient split by a
hash of the patient id (70 / 10 / 20 %). PET only (no CT): uptake divided by the body's median uptake so SUV, Bq/mL
and unitless volumes give the same input; 3.2 × 3.2 × 3 mm grid; 2.5D (each axial slice with its neighbours).

Model: ResNet-34 U-Net, 256 px, 25 epochs; v2 trained on the 87 training patients downloaded at the time (123 in
total), every tumour slice (≤ 48 per patient) plus up to 72 tumour-free body slices per patient. Slice-level test:
false regions on 3.6 % of tumour-free slices (v1: 12.3 %).

Clinical evaluation, per scan in 3D, every validation and test volume through the deployed path
(normalise → probabilities → original voxel grid → connected regions). The operating point (region peak ≥ 0.66, no
minimum volume) maximises the mean per-scan lesion F1 on the 27 validation patients. Pre-specified rule on test:
deployed only if region precision ≥ 0.50 and a lesion is found on ≥ 70 % of scans.

| | Validation (27 scans, 1 557 lesions) | Test (42 scans, 722 lesions) | Test, fresh patients (23 scans, 421 lesions) |
|---|---|---|---|
| Drawn regions on an expert lesion (precision) | 0.90 | **0.73** | 0.73 |
| False regions per scan | 3.7 | **2.4** | 2.2 |
| Scans with a lesion found | 85 % | **83 %** | 83 % |
| Lesions outlined (all / ≥ 1 mL) | 53 % / 91 % | **33 % / 54 %** | 28 % / 50 % |
| Dice per scan (mean / median) | 0.49 / 0.64 | 0.45 / 0.53 | 0.40 / 0.48 |
| Missed tumour volume per scan (mean) | 15 mL | 79 mL | 121 mL |

**v1 failed the rule** (19 test patients: precision 0.38, 18 false regions per scan, although 62 % of lesions were
found): its operating point pooled the validation lesions and one patient with ~1 000 lesions decided it. v2 changed
the selection to the per-scan mean and added tumour-free slices. The 19 v1 test patients had been seen once, so v2
is also reported on the 23 test patients added afterwards ("fresh"): the figures agree. Without the region cut-off
(pixel threshold only) the test figures would be precision 0.62, 4.9 false regions per scan and 39 % of lesions.

Limits: the gap between validation and test sensitivity (53 % vs 33 %) shows patient-to-patient variation that 27
validation patients do not capture; small lesions are mostly missed; false alarms on tumour-free scans (where
physiological brain, heart, kidney and bladder uptake is all there is) are not measured. End-to-end API test on the
test patient with the largest tumour burden (`tests/test_pet.py`): outline overlaps the expert tumour, slices visible
in the viewer, no malignancy verdict; a 2D PET image gets the reason no diagnosis is made.

## PET uptake measurements (round 11)
Image Analysis (no model). Implemented and tested on two real AutoPET whole-body FDG volumes: display window from zero uptake to the 99.5th
percentile of tracer-containing voxels; tracer-distribution outline; highest-uptake focus (50 %-of-peak isocontour
connected to the hottest voxel) with its location in thirds of the body extent; peak-to-background ratio and focus
volume; comparison of two PET studies by these whole-scan measurements (no registration, no lesion matching, trends
not interpreted). SUVbw is computed only from a complete DICOM calibration (Units BQML, decay correction START,
ATTN+DECY, weight, injected dose, half-life, injection and series time, acquisition not before series time); only
the factor is stored. NIfTI carries no calibration, so SUV is never shown for it and the reason is stated.

## Mammography lesions (round 11) — `train_specialist.py mammography_lesion_segment_v1`, `select_mammography_regions.py`
Data: CBIS-DDSM (Lee RS et al. Sci Data 2017;4:170177; TCIA, CC BY 3.0) processed full-field JPEGs with lesion masks
(HuggingFace FLARE25-Agent-Xray/CBIS-DDSM-SEG): 2 425 mammograms after merging abnormalities per image; an image is
used only when all of its lesion masks downloaded and decode fully. Official training/test split; 10 % of training
patients held out for selection: 1 642 train / 169 validation / 614 test. **The official split is not patient-
disjoint**: CBIS-DDSM splits masses and calcifications separately and 25 patients appear in both lists (39 test
mammograms; 19 images carry a training lesion and a test lesion). Found after training; independent figures below use
the 587 test mammograms of patients without any training image (`cbis_train_patients`). The training script's own
test numbers (`mammography_lesion_segment_v1.json`: Dice 0.52 on mass images) include those 39 images. ConvNeXt-T
U-Net, 768 px letterbox, 2 classes (mass, calcification), 30 epochs (46 min, RTX 4070), best validation epoch kept.

At the pixel threshold alone the outlines were unusable as findings (test: masses found 76 % but a mass region on
56 % of mass-free mammograms; calcification regions on 93 % of calcification-free ones). Pre-specified rule: each
region is kept only if its most confident pixel reaches a per-class cut-off that maximises (lesion found − false
region) on validation; a class is reported only if that difference is ≥ 0.30 on test. Test was first scored on all
614 images (mass 60.4 % / 25.3 %, calcification 43.7 % / 18.8 %), then re-scored on the patient-disjoint 587 after the
overlap was found; the cut-offs come from validation and did not change, nor did either reporting decision.

| Class | Cut-off | Test: lesions outlined | Test: false region on mammograms without it | Drawn regions on the outline | Reported? |
|---|---|---|---|---|---|
| Mass | 0.98 | 59.8 % of 321 | 24.8 % of 266 | 59 % | **yes** (J 0.35) |
| Calcification cluster | 0.98 | 44.1 % of 270 | 18.9 % of 317 | 53 % | no (J 0.25) |

Limits: every CBIS-DDSM image contains a lesion, so "without it" means "with the other lesion type" and the false-
alarm rate on normal screening mammograms is unknown; digitised film, not full-field digital mammography; benign and
malignant masses are both "mass" (no malignancy output). End-to-end check through the API on the same test images:
see below.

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
`backend/tests` — 134 tests, all passing on 2026-11-21 (round 11 added: Image Analysis structures on real CT / MRI / PET / histology / blood-film / malaria / ultrasound / endoscopy images; PET uptake outline without invented SUV; SUVbw factor against a hand-computed header and six incomplete headers; PET comparison by uptake measurements on two real AutoPET volumes; mammography mass outlined on the radiologist region of a CBIS-DDSM test image without a malignancy verdict; mammography capability row; indeterminate regions named by the area). Earlier: 97 tests (all passing, 2026-11-14; round 7 added: feature × action permissions and record scopes, explicit sharing incl. derived records and its audit, system-section permissions, soft user deletion, chest disease thresholds / independent policy / overlays only where validated / "not assessed" categories / TB label kept off consolidation films). Earlier: study editing keeps images, analyses and DICOM metadata; a corrected modality makes earlier analyses non-current; labelled regions are genuine and clinically named; reports/treatment follow the selected study; image-quality report; no lesion outside the outlined lungs; round 3: shared per-study analysis reuse, single-image MRI routing
without BraTS sequences, triage bands, non-diagnostic description filter, inconclusive treatment, CXR end-to-end with
triage-gated labels / structures / observations, technical details for administrators only; plus (earlier): clinical wording never exposes component names or scores, assistant intent routing, report finalisation only after clinician review (final report from confirmed findings only), legacy analyses derive abnormalities from their genuine localisations, PubMed response cache, diagnosis view (only genuine regions, primary first, no-abnormality
statement), result hidden until an analysis completes, single-region overlays, finding-driven treatment (no free-text
topics, "No abnormality detected by the current model"), comparison comparability rules, letterbox geometry and lesion
grouping, cited explanations for every lesion type, plus DICOM/NIfTI/raster decoding and de-identification, RAS geometry,
rendering orientation, encryption/tamper detection, secure deletion, access control and roles,
CSRF origin check, retention, evidence typing, citation verification, dose stripping, retrieval,
PDF/DOCX export, live PubMed, and end-to-end inference (CXR, CT gate, modality refusal,
pathology tiling, density regression, registration).
