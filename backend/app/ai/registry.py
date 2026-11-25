"""Model cards for every model MedVision runs.

``published_performance`` is quoted from the model authors' documentation (source
given). ``evaluation_file`` points at results MedVision reproduced itself with the
scripts in /scripts; when that file does not exist the model is *not independently
evaluated* and the UI says so.
"""

from __future__ import annotations

import json

from app.core.config import get_settings

NOT_FOR_DIAGNOSIS = "Authors state: 'This is an example, not to be used for diagnostic purposes.'"

MODEL_CARDS: list[dict] = [
    {
        "id": "xrv-densenet121-all",
        "name": "TorchXRayVision DenseNet121 (densenet121-res224-all)",
        "version": "torchxrayvision 1.x weights 'all'",
        "task": "Multi-label classification of 18 findings on frontal chest radiographs",
        "modalities": ["CXR"],
        "outputs": "Per-finding score normalised to the model's operating point (0.5 = threshold). "
        "Scores are not calibrated probabilities.",
        "training_data": "NIH ChestX-ray14, PadChest, CheXpert, MIMIC-CXR, Google NIH relabels, OpenI and "
        "RSNA Pneumonia (Kaggle) combined - predominantly adult chest radiographs "
        "(weights file nih-pc-chex-mimic_ch-google-openi-kaggle-densenet121).",
        "license": "Apache-2.0 (code and weights); training datasets carry their own research-use terms.",
        "source": "https://github.com/mlmed/torchxrayvision",
        "citation": "Cohen JP et al. TorchXRayVision: A library of chest X-ray datasets and models. "
        "MIDL 2022. arXiv:2111.00595",
        "published_performance": "Per-dataset AUROCs are reported in the paper (arXiv:2111.00595); not "
        "re-quoted here.",
        "intended_use": "Research on chest X-ray findings; decision support only.",
        "limitations": [
            "Labels were mined from radiology reports (NLP), so training labels are noisy.",
            "Not validated on paediatric, lateral, portable/ICU-specific or post-surgical films.",
            "Scores depend on acquisition/processing; they are not calibrated probabilities.",
            "Provides no localisation; MedVision's heatmaps are Grad-CAM explanations only.",
            "Shown as secondary label scores: display thresholds were recalibrated to 95% specificity on normal "
            "adult radiographs (Shenzhen train split); per-label accuracy is only measured for labels that match "
            "Shenzhen radiologist lesion types.",
        ],
        "evaluation_file": "cxr_pneumonia_kermany.json",
    },
    {
        "id": "medvision-cxr-lesion",
        "name": "MedVision CXR lesion model (DenseNet121 U-Net, Shenzhen-trained)",
        "version": "1.0 (cxr_lesion_v1)",
        "task": "Tuberculosis-pattern abnormality classification and lesion segmentation (7 lesion groups) on "
        "frontal chest radiographs",
        "modalities": ["CXR"],
        "outputs": "Calibrated probability of a TB-pattern abnormality (temperature scaling) with a validated "
        "decision threshold; per-pixel lesion probability maps turned into individual lesion regions.",
        "training_data": "NLM Shenzhen chest X-ray set (Shenzhen No.3 People's Hospital, China; 326 normal, 336 "
        "TB; radiologist lesion masks, Yang et al. 2022), 70/15/15 split; encoder initialised from the "
        "TorchXRayVision 'all' DenseNet121.",
        "license": "Weights trained by MedVision on public NLM data (Shenzhen set: free use with citation).",
        "source": "scripts/train_cxr_lesion.py (this repository)",
        "citation": "Jaeger S et al. Two public chest X-ray datasets for computer-aided screening of pulmonary "
        "diseases. Quant Imaging Med Surg 2014 (PMID 25525580); Yang F et al. Data (Basel) 2022 (PMID 36381384).",
        "published_performance": "Trained by MedVision; no external publication. See the independent "
        "evaluation (Shenzhen held-out test and Montgomery external test).",
        "intended_use": "Decision support for TB screening/triage of adult frontal chest radiographs and "
        "localisation of the abnormal regions that drive the result. Not a diagnosis of tuberculosis.",
        "limitations": [
            "Trained on TB screening data from one hospital: 'abnormal' means TB-related findings. Other diseases "
            "(heart failure, pneumothorax, lung cancer, interstitial disease) were not in the training labels and "
            "may be missed or labelled as TB-pattern.",
            "External validation is limited to one US dataset (Montgomery, 138 images); performance on other "
            "populations, paediatric, portable/ICU, lateral and post-surgical films is unknown.",
            "Lesion regions follow one radiologist's annotation style; boundaries are approximate, and "
            "inter-reader agreement on the same images is itself moderate (see evaluation).",
            "Calibration was fitted on 99 validation images; probabilities may be miscalibrated in other "
            "populations with different TB prevalence.",
        ],
        "evaluation_file": "cxr_lesion_shenzhen_montgomery.json",
    },
    {
        "id": "xrv-chestxdet-pspnet",
        "name": "ChestX-Det PSPNet anatomical segmentation (TorchXRayVision baseline)",
        "version": "pspnet_chestxray_best_model_4",
        "task": "Segmentation of 14 thoracic structures (lungs, heart, aorta, mediastinum, clavicles, ...)",
        "modalities": ["CXR"],
        "outputs": "Per-structure probability maps (thresholded at 0.5).",
        "training_data": "ChestX-Det (subset of NIH ChestX-ray14 with structure annotations).",
        "license": "Apache-2.0 (TorchXRayVision)",
        "source": "https://github.com/mlmed/torchxrayvision",
        "citation": "Lian J et al. A structure-aware relation network for thoracic diseases detection "
        "and segmentation. IEEE TMI 2021.",
        "published_performance": "Not published with the weights.",
        "intended_use": "Anatomical context: lung fields, heart silhouette, cardiothoracic ratio.",
        "limitations": [
            "Segments anatomy, not abnormalities.",
            "Heart segmentation (and therefore the cardiothoracic ratio) is not independently validated by "
            "MedVision; only lung masks were evaluated.",
            "Cardiothoracic ratio is only meaningful on PA projections at adequate inspiration.",
        ],
        "evaluation_file": "cxr_lung_segmentation_montgomery.json",
    },
    {
        "id": "monai-lung-nodule-retinanet",
        "name": "MONAI lung_nodule_ct_detection (3D RetinaNet)",
        "version": "bundle 0.6.9",
        "task": "Detection of lung nodules on chest CT (3D bounding boxes)",
        "modalities": ["CT"],
        "outputs": "3D boxes with detection scores.",
        "training_data": "LUNA16 (derived from LIDC-IDRI), official 10-fold split, trained on fold 0.",
        "license": "Apache-2.0 (bundle); LIDC-IDRI data CC BY 3.0.",
        "source": "https://github.com/Project-MONAI/model-zoo/tree/dev/models/lung_nodule_ct_detection",
        "citation": "Lin TY et al. Focal loss for dense object detection. ICCV 2017.",
        "published_performance": "COCO metrics on LUNA16 fold 0 validation: mAP 0.852, mAR 0.998, "
        "AP(IoU=0.1) 0.858, AR(IoU=0.1) 1.0 (bundle README).",
        "intended_use": NOT_FOR_DIAGNOSIS,
        "limitations": [
            NOT_FOR_DIAGNOSIS,
            "LUNA16 excludes nodules < 3 mm and scans with slice thickness > 2.5 mm.",
            "Does not characterise nodules (solid/sub-solid, benign/malignant).",
            "Box extents approximate size; they are not a segmentation-based diameter.",
            "When GPU memory is limited a reduced 256x256x128 sliding window is used (independently evaluated "
            "CPM 0.772 vs 0.818 for the default window); the window used is recorded in each result.",
        ],
        "evaluation_file": "ct_nodule_luna16_subset0_patch512x512x192.json",
    },
    {
        "id": "medvision-cxr-triage",
        "name": "MedVision chest radiograph triage (normal / indeterminate / abnormal)",
        "version": "1.0 (cxr_triage_v1)",
        "task": "Overall normal / indeterminate / abnormal assessment of a frontal chest radiograph; gates which "
        "disease-pattern labels may be shown",
        "modalities": ["CXR"],
        "outputs": "Probability of an abnormal radiograph from a logistic model over the lesion model and "
        "TorchXRayVision outputs, with a normal cut-off and an abnormal cut-off (between them: indeterminate).",
        "training_data": "Shenzhen validation split (99 adults, TB vs normal) and PneumoniaMNIST train (4708 "
        "children, pneumonia vs normal), equal dataset weight. No new image model: it combines existing outputs.",
        "license": "Fitted by MedVision on public data (scripts/evaluate_cxr_triage.py).",
        "source": "scripts/evaluate_cxr_triage.py (this repository)",
        "citation": "Jaeger S et al. Two public chest X-ray datasets for computer-aided screening of pulmonary "
        "diseases. Quant Imaging Med Surg 2014;4(6):475-7. Kermany DS et al. Cell 2018;172(5):1122-31.",
        "published_performance": "MedVision-trained; see the independent evaluation.",
        "intended_use": "Decide whether a chest radiograph is reported as normal, indeterminate or abnormal; "
        "decision support only.",
        "limitations": [
            "Validated on adult TB screening films and paediatric pneumonia films only; other diseases (e.g. "
            "pneumothorax, heart failure, fractures, lung cancer) were not part of its validation.",
            "Indeterminate results (15-25% of held-out films) need clinical correlation.",
            "The tuberculosis-pattern label is shown only on films it calls abnormal; disease findings of the chest "
            "disease model are reported on their own validated thresholds and make the film abnormal.",
        ],
        "evaluation_file": "cxr_triage.json",
    },
    {
        "id": "medvision-cxr-disease",
        "name": "MedVision chest radiograph disease findings (NIH-trained DenseNet-121 + PadChest DenseNet-121)",
        "version": "2.0 (cxr_disease_v2)",
        "task": "Disease-specific findings on a frontal chest radiograph. Evaluated for airspace consolidation "
        "(possible pneumonia), pneumothorax, pleural effusion, pulmonary oedema, atelectasis, cardiomegaly and "
        "pulmonary nodule or mass; only categories reaching test AUROC >= 0.70 are reported (see the evaluation)",
        "modalities": ["CXR"],
        "outputs": "One score per finding category from the model selected for that category on validation patients, "
        "with a per-category threshold (maximum F1 at validation specificity >= 0.85); categories that failed the "
        "evaluation are never reported.",
        "training_data": "MedVision DenseNet-121 (320 px) trained on NIH ChestX-ray14 archives 001-006 (40,128 training "
        "films; official patient-level split, 10% of train_val patients held out for validation), initialised from the "
        "NIH-independent TorchXRayVision MIMIC-CXR weights; plus the TorchXRayVision PadChest DenseNet-121 (no NIH "
        "data), which validation selected for cardiomegaly.",
        "license": "TorchXRayVision weights: Apache-2.0; NIH ChestX-ray14: public domain; MedVision weights and "
        "selection: scripts/train_cxr_disease.py, scripts/select_cxr_disease.py.",
        "source": "scripts/train_cxr_disease.py and scripts/select_cxr_disease.py (this repository); "
        "https://github.com/mlmed/torchxrayvision",
        "citation": "Wang X et al. ChestX-ray8: hospital-scale chest X-ray database and benchmarks. CVPR 2017. "
        "Cohen JP et al. TorchXRayVision: a library of chest X-ray datasets and models. MIDL 2022.",
        "published_performance": "See the independent evaluation (NIH official test split, 10,402 films).",
        "intended_use": "Name the specific radiographic finding behind an abnormal chest radiograph; decision "
        "support only, every finding needs clinician review.",
        "limitations": [
            NOT_FOR_DIAGNOSIS,
            "Reported categories reach test AUROC 0.70-0.80 only (pneumothorax 0.70, effusion 0.76, oedema 0.72, "
            "cardiomegaly 0.80): sensitivity is 17-70% and many findings are missed.",
            "Consolidation / pneumonia, atelectasis and nodule or mass stayed below AUROC 0.70 on the test split and are "
            "listed as 'not assessed', never as negative.",
            "NIH labels were mined from reports and are noisy; the official test split consists largely of follow-up "
            "films of chronically ill patients: a disease was reported on 39% of its 'No Finding' films (2-4% of "
            "external normal adult films, 12% of normal paediatric films).",
            "Trained on 6 of the 12 NIH archives (the others could not be downloaded in time).",
            "Tuberculosis is not a category; TB-like features come from the separate TB-pattern rule.",
            "Regions are outlined only for categories whose localiser found most radiologist-outlined lesions "
            "(ChestX-Det); pneumothorax is never outlined.",
            "Paediatric, portable/AP and lateral films are under-represented in the evaluation.",
        ],
        "evaluation_file": "cxr_disease_v2_selection.json",
    },
    {
        "id": "medvision-brain-mri-2d",
        "name": "MedVision single-image brain MRI model (ResNet-34 U-Net)",
        "version": "1.0 (brain_mri_2d_v1)",
        "task": "Brain tumour presence, likely type (meningioma, glioma, pituitary tumour) and tumour outline on a "
        "single 2D MRI slice",
        "modalities": ["MR"],
        "outputs": "Class probabilities (no tumour / three tumour types) and a per-pixel tumour map; validated "
        "presence thresholds and a minimum region size.",
        "training_data": "Figshare brain tumour dataset (Cheng et al., 3064 contrast-enhanced T1 slices, 233 "
        "patients, radiologist masks; CC BY 4.0), MSD Task01 BraTS slices (FLAIR, T1, T1-Gd, T2) and IXI normal "
        "brains (T1, T2; CC BY-SA 3.0); split by patient 70/15/15.",
        "license": "Weights trained by MedVision on public data (scripts/train_brain_mri_2d.py).",
        "source": "scripts/train_brain_mri_2d.py (this repository)",
        "citation": "Cheng J et al. Enhanced performance of brain tumor classification via tumor region "
        "augmentation and partition. PLoS One 2015;10(10):e0140381.",
        "published_performance": "MedVision-trained; see the independent evaluation.",
        "intended_use": "Single-slice brain MRI decision support when the four BraTS sequences are not available.",
        "limitations": [
            "One slice cannot show a whole tumour or exclude a tumour elsewhere in the brain.",
            "Tumour types other than meningioma, glioma and pituitary tumour (e.g. metastases, lymphoma, abscess) "
            "were not in the training data and may be misnamed.",
            "Tumour-type labels come from one public dataset of contrast-enhanced T1 slices; type accuracy on other "
            "sequences is not established.",
        ],
        "evaluation_file": "brain_mri_2d.json",
    },
    {
        "id": "monai-brats-segresnet",
        "name": "MONAI brats_mri_segmentation (SegResNet)",
        "version": "bundle 0.5.4",
        "task": "Segmentation of glioma sub-regions (TC, WT, ET) from T1c, T1, T2, FLAIR MRI",
        "modalities": ["MR"],
        "outputs": "Voxel masks for tumour core, whole tumour, enhancing tumour.",
        "training_data": "BraTS 2018 (285 cases; 200 train / 42 validation / 43 test split by MONAI).",
        "license": "Apache-2.0 (bundle); BraTS data under challenge terms.",
        "source": "https://github.com/Project-MONAI/model-zoo/tree/dev/models/brats_mri_segmentation",
        "citation": "Myronenko A. 3D MRI brain tumor segmentation using autoencoder regularization. "
        "BrainLes 2018. arXiv:1810.11654",
        "published_performance": "Validation Dice: TC 0.8559, WT 0.9026, ET 0.7905 (bundle README).",
        "intended_use": NOT_FOR_DIAGNOSIS,
        "limitations": [
            NOT_FOR_DIAGNOSIS,
            "Requires four co-registered, skull-stripped sequences at ~1 mm (BraTS preprocessing).",
            "Trained on gliomas only; behaviour on metastases, lymphoma or healthy brains is unvalidated.",
        ],
        "evaluation_file": "mri_brats_msd_task01.json",
    },
    {
        "id": "monai-breast-density-inceptionv3",
        "name": "MONAI breast_density_classification (InceptionV3)",
        "version": "bundle 0.1.8",
        "task": "BI-RADS breast composition category A-D from a mammogram",
        "modalities": ["MG"],
        "outputs": "Sigmoid score per category; the highest is reported.",
        "training_data": "Mayo Clinic mammograms (not public).",
        "license": "Apache-2.0 (bundle)",
        "source": "https://github.com/Project-MONAI/model-zoo/tree/dev/models/breast_density_classification",
        "citation": "Gupta V et al. A multi-reconstruction study of breast density estimation using Deep "
        "Learning. arXiv:2202.08238",
        "published_performance": "No metrics in the bundle documentation.",
        "intended_use": NOT_FOR_DIAGNOSIS,
        "limitations": [
            NOT_FOR_DIAGNOSIS,
            "Grades density only; masses and calcification clusters come from the separate MedVision mammography lesion model.",
            "No public test set; only a 16-image sanity check on bundle samples was possible.",
        ],
        "evaluation_file": "mammo_density_bundle_samples.json",
    },
    {
        "id": "monai-pathology-tumor-resnet18",
        "name": "MONAI pathology_tumor_detection (ResNet18)",
        "version": "bundle 0.6.4",
        "task": "Metastasis probability for 224 px H&E lymph-node tiles (Camelyon16, level 0)",
        "modalities": ["PATH"],
        "outputs": "Per-tile metastasis probability (tile grid).",
        "training_data": "Camelyon16 whole-slide images (sentinel lymph nodes, breast cancer metastases).",
        "license": "Apache-2.0 (bundle); ImageNet-initialised (non-commercial weights noted by authors).",
        "source": "https://github.com/Project-MONAI/model-zoo/tree/dev/models/pathology_tumor_detection",
        "citation": "Camelyon16 challenge; Bejnordi BE et al. JAMA 2017;318(22):2199-2210.",
        "published_performance": "0.90 accuracy on validation patches; FROC 0.72 on 48 Camelyon16 test "
        "slides (bundle README).",
        "intended_use": NOT_FOR_DIAGNOSIS,
        "limitations": [
            NOT_FOR_DIAGNOSIS,
            "Expects ~40x (0.24 um/px) lymph-node tissue; magnification of uploads cannot be verified.",
            "Whole-slide images are not supported; upload tiles/regions.",
            "Other tissue types are out of domain and are NOT detected as such: on colorectal H&E tiles "
            "(PathMNIST) it produced metastasis scores up to 0.96. Use only on lymph-node sections.",
        ],
        "evaluation_file": None,
    },
    {
        "id": "biomedclip-modality",
        "name": "BiomedCLIP ViT-B/16 + PubMedBERT (zero-shot)",
        "version": "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        "task": "Zero-shot modality recognition and non-medical image detection",
        "modalities": ["*"],
        "outputs": "Softmax over 14 modality prompt ensembles.",
        "training_data": "PMC-15M: 15 million figure-caption pairs from PubMed Central.",
        "license": "MIT",
        "source": "https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        "citation": "Zhang S et al. BiomedCLIP. arXiv:2303.00915",
        "published_performance": "Zero-shot results on several benchmarks in the paper; modality "
        "recognition with these prompts is not reported by the authors.",
        "intended_use": "Validate declared modality; flag unsupported / non-medical uploads.",
        "limitations": ["Zero-shot; prompts chosen by MedVision; see independent evaluation."],
        "evaluation_file": "modality_biomedclip.json",
    },
    {
        "id": "qwen3-vl-8b",
        "name": "Qwen3-VL 8B Instruct (Ollama, Q4_K_M)",
        "version": "qwen3-vl:8b-instruct (Q4_K_M)",
        "task": "Language generation for reports/answers grounded in retrieved evidence; optional general "
        "visual description",
        "modalities": ["*"],
        "outputs": "Text with inline evidence citations, verified post hoc.",
        "training_data": "General web-scale multimodal data (not medically validated).",
        "license": "Apache-2.0",
        "source": "https://ollama.com/library/qwen3-vl",
        "citation": "Qwen Team, Qwen3-VL (2025). https://github.com/QwenLM/Qwen3-VL",
        "published_performance": "No validated medical-imaging diagnostic performance.",
        "intended_use": "Wording and synthesis only. Never used as the source of a diagnostic finding.",
        "limitations": [
            "May hallucinate; every sentence is checked against cited evidence and flagged when unsupported.",
            "Visual descriptions are labelled 'unverified' and never become findings.",
        ],
        "evaluation_file": None,
    },
]


# ------------------------------------------------------------------------------------------------ specialist models
# Trained and evaluated by MedVision with scripts/train_specialist.py (task definitions: scripts/specialist_data.py).
# ``artefact`` names the config/weights stem in data/models/medvision; the evaluation file has the same stem.

TRAINED = (
    "Trained by MedVision; no external publication. See the independent evaluation (held-out test split)."
)
ONE_IMAGE = (
    "Analyses one 2D image at a time; it never sees the rest of the examination or the clinical context."
)


def _specialist(
    id_,
    artefact,
    name,
    task,
    modalities,
    training_data,
    license_,
    citation,
    intended,
    limitations,
    scan_evaluation=None,
):
    """``scan_evaluation``: a per-scan evaluation file of a model that reads whole volumes (not one 2D image)."""
    return {
        "id": id_,
        "artefact": artefact,
        "name": name,
        "version": f"{artefact.rsplit('_v', 1)[1]}.0 ({artefact})",
        "task": task,
        "modalities": modalities,
        "outputs": {
            "classify": "Temperature-scaled class probabilities; below the validated confidence threshold the result is "
            "reported as indeterminate.",
            "segment": "Per-pixel lesion probability; regions above the validated pixel threshold are outlined.",
            "detect": "Labelled boxes with detection scores above per-class thresholds chosen on validation data.",
        }[task.split(":")[0]],
        "task_kind": task.split(":")[0],
        "training_data": training_data,
        "license": license_,
        "source": "scripts/train_specialist.py (this repository)",
        "citation": citation,
        "published_performance": TRAINED,
        "intended_use": intended + " Decision support only; every result needs clinician review.",
        "limitations": limitations if scan_evaluation else [ONE_IMAGE, *limitations],
        "evaluation_file": f"{artefact}.json",
        "scan_evaluation_file": scan_evaluation,
    }


for _c in (
    _specialist(
        "medvision-malaria-cell",
        "malaria_cell_v1",
        "MedVision malaria cell classifier (ConvNeXt-T)",
        "classify: Plasmodium-infected vs uninfected single red blood cell (Giemsa-stained thin film)",
        ["MICRO"],
        "NIH/NLM malaria cell images: 27,558 segmented red cells from 200 patients (Chittagong Medical College "
        "Hospital), split by patient.",
        "Weights trained by MedVision on public NLM data.",
        "Rajaraman S et al. Pre-trained convolutional neural networks as feature extractors toward improved malaria "
        "parasite detection in thin blood smear images. PeerJ 2018;6:e4568.",
        "Flag single red-cell images that show malaria parasites.",
        [
            "Visual parasite detection only; it does not identify the Plasmodium species or parasite density.",
            "Trained on P. falciparum cells from one hospital; other species, stains and microscopes are untested.",
            "Expects one segmented cell per image; whole-film fields use the film detector.",
        ],
    ),
    _specialist(
        "medvision-malaria-smear-detect",
        "malaria_smear_detect_v1",
        "MedVision malaria thin-film detector (Faster R-CNN)",
        "detect: red cells, parasite-infected red cells and white cells on a thin blood film field",
        ["MICRO"],
        "BBBC041 (Broad Bioimage Benchmark Collection): 1,364 Giemsa thin-film fields of P. vivax-infected blood with "
        "expert boxes; infected stages (ring, trophozoite, schizont, gametocyte) merged.",
        "Weights trained by MedVision; BBBC041 images CC BY-NC-SA 3.0.",
        "Hung J, Carpenter A. Applying faster R-CNN for object detection on malaria images. CVPR Workshops 2017. "
        "Ljosa V et al. Annotated high-throughput microscopy image sets for validation. Nat Methods 2012;9:637.",
        "Locate parasite-infected red cells on a thin-film field.",
        [
            "Trained on P. vivax images from one source; P. falciparum fields and other stains are untested.",
            "Counts refer to one field and are not a validated parasitaemia; species and stage are not reported.",
        ],
    ),
    _specialist(
        "medvision-blood-smear-detect",
        "blood_smear_detect_v1",
        "MedVision blood film cell detector (Faster R-CNN)",
        "detect: red blood cells, white blood cells and platelets on a peripheral blood film field",
        ["MICRO"],
        "BCCD: 364 peripheral blood film images (640x480) with VOC boxes, official split.",
        "MIT (BCCD); weights trained by MedVision.",
        "BCCD Dataset, https://github.com/Shenggan/BCCD_Dataset (MIT licence).",
        "Locate and count cells on a blood film field; locate white cells for typing.",
        [
            "Small single-laboratory dataset; overlapping red cells are under-counted.",
            "Counts are per field; they are not a full blood count.",
        ],
    ),
    _specialist(
        "medvision-blood-cell-type",
        "blood_cell_type_v2",
        "MedVision blood cell type classifier (ConvNeXt-T)",
        "classify: peripheral blood cell type (basophil, eosinophil, erythroblast, immature granulocyte, lymphocyte, "
        "monocyte, neutrophil, platelet)",
        ["MICRO"],
        "BloodMNIST 128 px (Acevedo et al. 2020): 17,092 CellaVision single-cell images from healthy donors, Hospital "
        "Clinic of Barcelona, plus 60% of Chula-WBC-8 (Chulalongkorn University, Bangkok; 4,645 cells) - two "
        "laboratories.",
        "CC BY 4.0 data; weights trained by MedVision.",
        "Acevedo A et al. A dataset of microscopic peripheral blood cell images for development of automatic "
        "recognition systems. Data Brief 2020;30:105474.",
        "Name the type of a single blood cell or of each white cell found on a film.",
        [
            "Trained on two laboratories. A version trained on one laboratory fell from 99.5% to 60.3% accuracy on the "
            "other laboratory's cells, so accuracy on a third laboratory's smears (e.g. BCCD-style photographs) must be "
            "expected to be lower than the measured figures and was not measured.",
            "Blast cells, atypical lymphocytes and other abnormal cells are not classes of this model and will be "
            "misnamed as the closest class.",
        ],
    ),
    _specialist(
        "medvision-polyp-segment",
        "polyp_segment_v1",
        "MedVision polyp segmentation (ConvNeXt-T U-Net)",
        "segment: colorectal polyp outline on a colonoscopy frame",
        ["ENDO"],
        "Kvasir-SEG: 1,000 polyp images with expert masks (Vestre Viken Health Trust, Norway), official split.",
        "Kvasir-SEG research licence; weights trained by MedVision.",
        "Jha D et al. Kvasir-SEG: A Segmented Polyp Dataset. MMM 2020, LNCS 11962:451-462.",
        "Outline polyps on colonoscopy frames.",
        [
            "Trained on frames that contain a polyp; flat lesions and frames from other endoscope vendors are untested.",
            "No patient identifiers in Kvasir-SEG: frames of one patient may occur in training and test.",
        ],
    ),
    _specialist(
        "medvision-gi-endoscopy",
        "gi_endoscopy_v1",
        "MedVision GI endoscopy classifier (ConvNeXt-T)",
        "classify: anatomical landmark, bowel preparation and pathological finding of an upper or lower GI "
        "endoscopy frame",
        ["ENDO"],
        "HyperKvasir labelled images (Simula / Baerum Hospital, Norway; 10,662 frames, 23 classes merged into 13; "
        "classes with fewer than 20 images - haemorrhoids, ileum - excluded).",
        "CC BY 4.0 data; weights trained by MedVision.",
        "Borgli H et al. HyperKvasir, a comprehensive multi-class image and video dataset for "
        "gastrointestinal endoscopy. Sci Data 2020;7:283.",
        "Name the landmark or finding shown on an endoscopy frame.",
        [
            "Frame-level labels from one hospital; frames of one procedure may occur in training and test (no patient "
            "identifiers), so measured accuracy can be optimistic.",
            "Findings outside the 13 classes (e.g. tumours, bleeding, Crohn's disease, haemorrhoids) are not detected and "
            "may be misnamed.",
        ],
    ),
    _specialist(
        "medvision-skin-lesion",
        "skin_lesion_v1",
        "MedVision dermoscopic lesion classifier (ConvNeXt-T)",
        "classify: dermoscopic lesion type (melanoma, basal cell carcinoma, actinic keratosis/intraepithelial "
        "carcinoma, naevus, benign keratosis, dermatofibroma, vascular lesion)",
        ["DERM"],
        "HAM10000 (ISIC 2018 Task 3 training set, 10,015 dermoscopic images, Vienna and Queensland), split by lesion; "
        "official ISIC 2018 test set (1,512 images) as an independent test.",
        "CC BY-NC 4.0 data; weights trained by MedVision.",
        "Tschandl P et al. The HAM10000 dataset, a large collection of multi-source dermatoscopic "
        "images of common pigmented skin lesions. Sci Data 2018;5:180161.",
        "Dermoscopic pattern of a pigmented skin lesion.",
        [
            "Trained on dermoscopic images of predominantly light-skinned patients; clinical (non-dermoscopic) photos "
            "and darker skin types are under-represented.",
            "Only the seven HAM10000 categories are known; other lesions (e.g. squamous cell carcinoma, Merkel cell "
            "carcinoma) will be misnamed.",
        ],
    ),
    _specialist(
        "medvision-skin-lesion-segment",
        "skin_lesion_segment_v1",
        "MedVision skin lesion segmentation (ConvNeXt-T U-Net)",
        "segment: outline of a dermoscopic skin lesion",
        ["DERM"],
        "HAM10000 lesion masks (Tschandl et al. 2020), split by lesion.",
        "CC BY-NC 4.0 data; weights trained by MedVision.",
        "Tschandl P, Rinner C et al. Human-computer collaboration for skin cancer recognition. Nat Med 2020;26:1229.",
        "Outline the lesion on a dermoscopic image.",
        [
            "Masks were produced semi-automatically and reviewed; outlines of faint lesion borders are approximate."
        ],
    ),
    _specialist(
        "medvision-retinal-oct",
        "retinal_oct_v1",
        "MedVision retinal OCT classifier (ConvNeXt-T)",
        "classify: retinal OCT B-scan as choroidal neovascularisation, diabetic macular oedema, drusen or normal",
        ["OCT"],
        "Kermany et al. 2018 OCT set (OCTMNIST 224 px release; 109,309 Spectralis B-scans), official patient-separated "
        "test set.",
        "CC BY 4.0 data; weights trained by MedVision.",
        "Kermany DS et al. Identifying medical diagnoses and treatable diseases by image-based deep learning. "
        "Cell 2018;172(5):1122-1131.",
        "Classify a macular OCT B-scan.",
        [
            "Only CNV, DME, drusen and normal are known: other conditions (e.g. central serous chorioretinopathy, macular "
            "hole, epiretinal membrane, retinal vein occlusion) will be misnamed as the closest class.",
            "Images from one device family (Heidelberg Spectralis).",
        ],
    ),
    _specialist(
        "medvision-breast-histology",
        "breast_histology_v1",
        "MedVision breast histopathology classifier (ConvNeXt-T)",
        "classify: benign vs malignant breast tumour pattern on an H&E field (trained on 4 benign and 4 malignant types)",
        ["PATH"],
        "BreakHis: 7,909 H&E images (40x-400x) of breast tumour biopsies from 82 patients (P&D Laboratory, Brazil), "
        "split by patient.",
        "BreakHis research licence; weights trained by MedVision.",
        "Spanhol FA et al. A Dataset for Breast Cancer Histopathological Image Classification. IEEE Trans Biomed Eng "
        "2016;63(7):1455-62.",
        "Assess whether an H&E field of a breast tumour shows a benign or a malignant pattern.",
        [
            "Reported as benign vs malignant only: the eight histological types were not separable across patients in "
            "the held-out test (accuracy 44%), so the type is never shown.",
            "Only 82 patients: test sets are small and confidence intervals are wide.",
            "Normal breast tissue, in-situ carcinoma and other tumour types are not classes and will be misnamed.",
        ],
    ),
    _specialist(
        "medvision-lung-colon-histology",
        "lung_colon_histology_v1",
        "MedVision lung and colon histopathology classifier (ConvNeXt-T)",
        "classify: lung adenocarcinoma, lung squamous cell carcinoma, benign lung, colon adenocarcinoma or benign colon "
        "on an H&E field",
        ["PATH"],
        "LC25000: 25,000 augmented images derived from 1,250 original H&E images (James A. Haley VA Hospital); "
        "augmented copies of one original were grouped before splitting.",
        "LC25000 research use; weights trained by MedVision.",
        "Borkowski AA et al. Lung and Colon Cancer Histopathological Image Dataset (LC25000). "
        "arXiv:1912.12142 (2019).",
        "Name the tissue type of a lung or colon H&E field.",
        [
            "Derived from only 1,250 original images of one centre; external accuracy is unknown.",
            "Other tumour types (e.g. small-cell carcinoma, metastases) are not classes.",
        ],
    ),
    _specialist(
        "medvision-breast-ultrasound",
        "breast_ultrasound_v1",
        "MedVision breast ultrasound classifier (ConvNeXt-T)",
        "classify: breast ultrasound image as normal, benign mass or mass suspicious for malignancy",
        ["US"],
        "BUSI: 780 breast ultrasound images of 600 women (Baheya Hospital, Cairo) with masks.",
        "CC BY 4.0 data; weights trained by MedVision.",
        "Al-Dhabyani W et al. Dataset of breast ultrasound images. Data Brief 2020;28:104863.",
        "Assess a breast ultrasound image for a mass and its benign or suspicious appearance.",
        [
            "Small single-centre dataset without patient identifiers (several images per woman may span splits).",
            "Not a BI-RADS assessment; biopsy decisions follow the full examination.",
        ],
    ),
    _specialist(
        "medvision-cxr-lesion-segment",
        "cxr_lesion_segment_v1",
        "MedVision chest finding localiser (ConvNeXt-T U-Net)",
        "segment: regions of consolidation, effusion, atelectasis, pneumothorax, nodule or mass and cardiomegaly on a "
        "frontal chest radiograph",
        ["CXR"],
        "ChestX-Det (Lian J et al. 2021): 3,578 NIH ChestX-ray14 radiographs with polygon outlines by three board-"
        "certified radiologists, official train/test split.",
        "Apache-2.0 annotations over public-domain NIH images; weights trained by MedVision.",
        "Lian J et al. A structure-aware relation network for thoracic diseases "
        "detection and segmentation. IEEE Trans Med Imaging 2021;40(8):2042-2052.",
        "Outline the region of a chest finding that the disease classifier reported.",
        [
            "Shown only for finding types whose outlines matched the radiologists' in at least half of the test cases; "
            "other findings are stated without a region.",
            "Outlines follow the annotators' style (whole-lobe consolidation outlines are large; small nodules are easily "
            "missed).",
        ],
    ),
    _specialist(
        "medvision-breast-ultrasound-segment",
        "breast_ultrasound_segment_v1",
        "MedVision breast ultrasound lesion segmentation (ConvNeXt-T U-Net)",
        "segment: outline of a breast mass on ultrasound",
        ["US"],
        "BUSI masks (benign and malignant images).",
        "CC BY 4.0 data; weights trained by MedVision.",
        "Al-Dhabyani W et al. Dataset of breast ultrasound images. Data Brief 2020;28:104863.",
        "Outline a breast mass on ultrasound.",
        ["Small single-centre dataset; outlines are approximate."],
    ),
    _specialist(
        "medvision-mammography-lesion",
        "mammography_lesion_segment_v1",
        "MedVision mammography lesion segmentation (ConvNeXt-T U-Net)",
        "segment: outline of breast masses on full-field mammograms (calcification output not reported)",
        ["MG"],
        "CBIS-DDSM full-field mammograms with radiologist lesion outlines (official training split).",
        "CBIS-DDSM CC BY 3.0 (TCIA); weights trained by MedVision.",
        "Lee RS et al. A curated mammography data set for use in computer-aided detection and diagnosis research. Sci Data 2017;4:170177.",
        "Outline candidate breast masses for radiologist review.",
        [
            "Official CBIS-DDSM test at the deployed region cut-off: 60 % of masses outlined; a false mass region on 25 % "
            "of mammograms without a mass. Trained and tested only on digitised-film mammograms that contain lesions: "
            "the false-alarm rate on normal screening mammograms is not measured.",
            "Calcification clusters are not reported (44 % found, false region on 19 %: below the reporting standard).",
            "Does not decide benign or malignant; BI-RADS assessment is made by a radiologist.",
        ],
    ),
    _specialist(
        "medvision-pet-lesion",
        "pet_lesion_segment_v2",
        "MedVision PET lesion segmentation (2.5D ResNet-34 U-Net)",
        "segment: 3D outline of tracer-avid lesions on whole-body FDG PET (PET only, no CT)",
        ["PT"],
        "autoPET-III FDG PET/CT training studies with manually outlined tumour lesions (lymphoma, melanoma, lung "
        "cancer); patient-level training / validation / test split.",
        "autoPET / TCIA FDG-PET-CT-Lesions, CC BY-NC 4.0; weights trained by MedVision.",
        "Gatidis S et al. A whole-body FDG-PET/CT dataset with manually annotated tumor lesions. Sci Data 2022;9:601.",
        "Outline candidate tracer-avid lesions on whole-body FDG PET for nuclear-medicine review.",
        [
            "Trained on a subset of autoPET (patients downloaded so far) that contains only scans with tumour: the "
            "false-alarm rate on tumour-free scans is not measured.",
            "Uses the PET volume alone; physiological, inflammatory and infectious uptake can be outlined. Does not "
            "decide malignancy or stage; no PET/CT fusion.",
            "Misses most small lesions: 33 % of autoPET test lesions outlined (54 % of lesions of 1 mL or more); 73 % "
            "of drawn regions lie on an expert lesion (scripts/evaluate_pet_lesions.py, stated with every finding).",
        ],
        scan_evaluation="pet_lesion_regions_v2.json",
    ),
):
    MODEL_CARDS.append(_c)

CARDS_BY_ID = {c["id"]: c for c in MODEL_CARDS}

# weight files per model (relative to the model directory): availability in the system views and routing
MODEL_WEIGHTS = {
    "xrv-densenet121-all": [
        "torchxrayvision/nih-pc-chex-mimic_ch-google-openi-kaggle-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt"
    ],
    "medvision-cxr-lesion": ["medvision/cxr_lesion_v1.pt"],
    "xrv-chestxdet-pspnet": ["torchxrayvision/pspnet_chestxray_best_model_4.pth"],
    "monai-lung-nodule-retinanet": ["monai/lung_nodule_ct_detection/models/model.pt"],
    "medvision-cxr-triage": ["medvision/cxr_triage_v1.json", "medvision/cxr_lesion_v1.pt"],
    "medvision-cxr-disease": [
        "medvision/cxr_disease_v2.json",
        "medvision/cxr_disease_v2.pt",
        "torchxrayvision/pc-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt",
    ],
    "medvision-brain-mri-2d": ["medvision/brain_mri_2d_v1.pt"],
    "monai-brats-segresnet": ["monai/brats_mri_segmentation/models/model.pt"],
    "monai-breast-density-inceptionv3": ["monai/breast_density_classification/models/model.pt"],
    "monai-pathology-tumor-resnet18": ["monai/pathology_tumor_detection/models/model.pt"],
    "biomedclip-modality": ["biomedclip/open_clip_pytorch_model.bin"],
}
MODEL_WEIGHTS.update(
    {
        c["id"]: [f"medvision/{c['artefact']}.json", f"medvision/{c['artefact']}.pt"]
        for c in MODEL_CARDS
        if "artefact" in c
    }
)


def card(model_id: str) -> dict:
    return CARDS_BY_ID[model_id]


def evaluation(model_id: str) -> dict | None:
    fname = CARDS_BY_ID[model_id].get("evaluation_file")
    if not fname:
        return None
    path = get_settings().data_dir / "evaluations" / fname
    return json.loads(path.read_text()) if path.exists() else None


# What each resolved modality can do in this installation (shown in the UI and used for routing).
MODALITY_SUPPORT = {
    "CXR": {
        "name": "Radiograph (X-ray), chest - frontal",
        "models": [
            "medvision-cxr-triage",
            "medvision-cxr-disease",
            "medvision-cxr-lesion",
            "xrv-densenet121-all",
            "xrv-chestxdet-pspnet",
        ],
    },
    "CT": {"name": "Chest CT", "models": ["monai-lung-nodule-retinanet"]},
    "MR": {
        "name": "Brain MRI (single images or slices; four-sequence volumes)",
        "models": ["medvision-brain-mri-2d", "monai-brats-segresnet"],
    },
    "MG": {
        "name": "Mammography",
        "models": ["monai-breast-density-inceptionv3", "medvision-mammography-lesion"],
    },
    "PATH": {
        "name": "Histopathology (H&E): breast, lung, colon and lymph-node tissue",
        "models": [
            "medvision-breast-histology",
            "medvision-lung-colon-histology",
            "monai-pathology-tumor-resnet18",
        ],
    },
    "XR": {"name": "Radiograph (X-ray), other body regions - description only", "models": []},
    "US": {
        "name": "Ultrasound (breast)",
        "models": ["medvision-breast-ultrasound", "medvision-breast-ultrasound-segment"],
    },
    "PT": {"name": "PET (whole-body FDG volumes)", "models": ["medvision-pet-lesion"]},
    "FUNDUS": {"name": "Retinal fundus photography", "models": []},
    "OCT": {"name": "Retinal OCT", "models": ["medvision-retinal-oct"]},
    "DERM": {
        "name": "Dermatology / dermoscopy",
        "models": ["medvision-skin-lesion", "medvision-skin-lesion-segment"],
    },
    "ENDO": {
        "name": "Endoscopy (gastrointestinal)",
        "models": ["medvision-gi-endoscopy", "medvision-polyp-segment"],
    },
    "MICRO": {
        "name": "Microscopy (blood films, malaria)",
        "models": [
            "medvision-malaria-cell",
            "medvision-malaria-smear-detect",
            "medvision-blood-smear-detect",
            "medvision-blood-cell-type",
        ],
    },
    "OTHER": {"name": "Unclassified", "models": []},
}
