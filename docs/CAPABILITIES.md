# Capabilities ledger

Status legend: **Validated** = performance measured by MedVision on public data (see
EVALUATION.md) · **Verified** = works end-to-end, checked with real data or a known-answer test, but
accuracy not measured · **Declined** = deliberately not supported · **Gap** = not implemented.
Nothing is clinically validated.

## Imaging modalities

| Modality | Status | What exists | What does not |
|---|---|---|---|
| Chest X-ray (frontal) | **Validated (triage), partially validated (disease patterns)**: normal / indeterminate / abnormal triage correct in 84.5 % (Shenzhen), 85.4 % (Montgomery, external) and 92.2 % (paediatric pneumonia, external) of decided films with 15–25 % indeterminate; TB pattern specificity 98 %, sensitivity 48 % (internal), 0 % external | Triage gating every disease label; airspace consolidation (sens 73 % / spec 96 % on paediatric pneumonia); TB pattern; segmented lesion regions in 7 groups located by lung side/zone; anatomy (14 structures, lungs validated Dice 0.87) + cardiothoracic ratio | TB head does not transfer to other sites (missed the user's TB film); no detector for pneumothorax, heart failure, cancer, fractures, devices; raw per-label scores hidden (admin view only); paediatric, lateral, ICU films not validated |
| Chest CT | **Validated** (LUNA16 subset0 FROC) | 3D nodule detection, boxes, size, side/zone, aerated-lung gate | No nodule characterisation (solid/sub-solid, malignancy), no lobar segmentation, no other CT pathologies |
| Brain MRI | **Validated (single image)**: tumour presence 96.9 % accuracy, Dice 0.77, type accuracy 97.8 % on patient-held-out slices; BraTS 3D: Dice reproduces published values on data overlapping training | Any single slice or image (JPEG/PNG/DICOM): tumour presence, outline, likely type (meningioma / glioma / pituitary), location on the slice, signal and shape; four co-registered sequences: glioma sub-region segmentation + volumes | Other tumour types not trained; non-contrast T1 sensitivity 80 %; tumour-free slices of tumour patients 13.6 % false calls; specificity on normal contrast-enhanced T1 not measurable; volumes analysed slice by slice are not separately validated |
| Mammography | **Verified** (16-image sanity check) | BI-RADS density A–D | No mass/calcification/cancer detection |
| Histopathology (H&E lymph node tiles) | **Verified** (functional; no accuracy measured) | Tile-level metastasis probability map + region box | Magnification and tissue type cannot be verified: a colorectal H&E mosaic (out of domain) received metastasis scores up to 0.96, so results are only meaningful on lymph-node sections; WSI not supported |
| Ultrasound, PET, fundus, OCT, dermatology, endoscopy, other radiographs, microscopy | **Description only** | Upload, viewing, modality recognition, measured image observations, a filtered non-diagnostic visual description (vision-language model, diagnostic sentences removed); usable in every section | No disease-detection model: no diagnostic findings are reported, never guessed |

## Platform requirements

| Requirement | Status | Notes |
|---|---|---|
| Upload DICOM/PNG/JPEG/TIFF/NIfTI/ZIP, volumes | Verified (tests on synthetic DICOM series, NIfTI 4D, rasters; real LUNA16 NIfTI) | MHD/NRRD and enhanced multi-frame geometry are approximate/unsupported |
| Modality identification / OOD | **Validated** (BiomedCLIP, 9 modalities) | Autoencoder OOD gate evaluated and rejected |
| Abnormality localisation from real outputs only | Verified + measured for CXR lesions | Diagnosis view lists, per finding, the regions from detection boxes / segmentation masks / tile maps; each is highlighted alone (mask label value or box); Grad-CAM is never used as a location and is excluded from the Diagnosis view |
| Image Analysis and Disease Diagnosis (Evidence highlighting) | Verified in browser (e2e) | Image Analysis: viewer, measured imaging observations, one Evidence control listing outlined anatomical structures and abnormalities, each highlighted alone with a short description. Disease Diagnosis: overall assessment, each supported finding with a short explanation, visible characteristics and its main region highlighted; Evidence lists all regions and cited references. Regions come only from segmentation / detection / tile outputs |
| Labelled disease localisation | Verified in browser (e2e) | Every supported abnormality is outlined (contour + box) with a disease-name badge on the image in Image Analysis, Disease Diagnosis, Reports, Treatment, Ask Medical AI and Comparative Analysis; badges stay attached when zooming, panning, resizing and changing slice; regions only from segmentation/detection outputs; non-pleural chest lesion regions mostly outside the outlined lungs are not shown (plausibility rule, not separately validated) |
| Image quality (Image Analysis) | Verified (tests + e2e) | Resolution, clarity, contrast, noise, exposure, blank borders, positioning (lungs cut off / asymmetric, head outside field of view, lung coverage on CT) and overall visibility from measurements of the image; simple presentation cut-offs, not a radiological quality grade |
| Study selection and editing | Verified in browser (e2e) | Each section (and Image A / Image B) keeps its own study selection, remembered per section; Image Library edit dialog for title, description, modality (validated), body part, patient reference, acquisition label; images, DICOM metadata and analyses unchanged; a corrected modality triggers re-analysis while earlier analyses are kept |
| Interactive viewer (zoom, pan, W/L, planes, overlays, original vs annotated) | Verified in browser | Server-rendered PNG slices; no MPR oblique planes or 3D rendering |
| Clinical imaging reports + PDF/DOCX | Verified (tests + e2e) | Sections: examination, technique/quality, overall assessment, anatomical findings, abnormalities (location, size, appearance), measurements, impression, differentials, sources. Marked as AI-generated and not clinician-signed; a clinician-confirmed section appears only for findings actually confirmed; administrator sign-off rebuilds the final report from confirmed findings |
| Medical assistant (Ask Medical AI): interpret, report, compare, treatment | Verified (e2e) | Works on Image Library studies only (general questions are in Medical Knowledge); rule-based intent routing; reuses the study's single shared analysis (one analysis per study and pipeline version for every section); streamed answers; sources listed under each answer |
| Comparative Analysis (image A vs image B) | Verified with known-answer tests + e2e | Large side-by-side viewers; written comparison with anatomical similarities, anatomical differences, abnormality comparison, quantitative measurements and a comparative clinical impression (also qualitative when images cannot be measured against each other); measured values: CXR zonal lung density after registration, lesion extent, CT nodule size, MRI volumes. Density-change thresholds are presentation rules, not validated change measures; no real longitudinal pairs for accuracy measurement |
| Medical knowledge RAG with citations, dates, maturity labels | Verified | Abstract-level evidence only (no full text); MedlinePlus is consumer-level |
| Treatment & clinical management | Verified (e2e) | Prepared automatically for the supported findings of the selected study, shown beside its labelled image: 12 sections (overview and significance, objectives, first-line and alternative approaches, medication classes and roles, non-pharmacological, surgical/procedural, investigations, monitoring, complications, prevention and prognosis, urgent warning signs, decisions for the treating clinician), ~1 000-1 500 words from 3 literature searches (up to 14 sources), citations, no doses; normal → "No abnormality identified", indeterminate → inconclusive notice. Study titles and notes are never used as diagnoses |
| Evidence verification and citations | Verified (unit tests + live outputs) | Every generated sentence is checked (citation validity + embedding similarity, a heuristic, not fact-checking); answers show numbered sources, and statements not matched to a source are summarised in one note instead of in-text marks; the full evidence view is in the administrator technical page and Medical Knowledge |
| Auth, roles, access control, audit, encryption, retention, secure deletion | Verified (tests) | No MFA/SSO, no lockout (see SECURITY.md) |
| Background jobs, GPU monitoring, 12 GB optimisation | Verified | LLM/vision VRAM time-sharing (Ollama asked to yield when idle): CT 18 s on GPU with full window instead of ≈10 min CPU fallback; reduced window on OOM |
| Docker deployment | Verified: images built, full stack started, health checks pass, CXR analysis on GPU inside the container and LLM Q&A via host Ollama through the web proxy | Backend image is 13.4 GB (CUDA PyTorch); single-host compose only, no orchestration |

## Known limitations of the AI outputs

* The CXR TB-pattern probability is temperature-calibrated on Shenzhen (ECE 0.10 internal) but miscalibrated
  externally (ECE 0.29 on Montgomery). All other classifier scores are uncalibrated and shown as scores
  relative to a threshold, never as probabilities.
* The generated text can still contain unsupported statements; they are flagged (wavy underline,
  counts in the verification summary), not removed. Only dosing statements are removed automatically.
* Retrieval depends on PubMed availability; when live search fails, answers fall back to the local
  index and say so in their warnings.
* Location statements derived from Grad-CAM or HU heuristics are labelled with their basis and are
  not anatomical segmentations.

## Remaining work (prioritised)

0. Multi-site CXR training/validation data (e.g. TBX11K, VinDr-CXR under its data-use agreement) and a site
   threshold-calibration workflow: the CXR model misses most TB on the external Montgomery set at the
   transferred threshold.
1. External, adult, full-resolution CXR evaluation (e.g. CheXpert/MIMIC test sets require data-use agreements).
2. Independent BraTS test data (e.g. BraTS 2021 validation with labels) and an independent pathology test set.
3. An openly licensed, validated CXR lesion detector (boxes) and lobar lung segmentation for CT.
4. Score calibration (temperature scaling) on representative local data before any clinical pilot.
5. Full-text guideline ingestion (e.g. NICE, ACR Appropriateness Criteria) with licensing review.
6. Database migrations (Alembic), MFA/SSO, account lockout, pixel-level de-identification.
7. Prospective reader study — the only way to establish clinical value.
