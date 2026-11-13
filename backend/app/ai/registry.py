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
            "Disease-pattern labels (tuberculosis pattern, airspace consolidation) are shown only on films it calls "
            "abnormal.",
        ],
        "evaluation_file": "cxr_triage.json",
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
            "Density only - does not detect masses, calcifications or cancer.",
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

CARDS_BY_ID = {c["id"]: c for c in MODEL_CARDS}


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
        "name": "Chest radiograph (frontal)",
        "models": [
            "medvision-cxr-triage",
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
    "MG": {"name": "Mammography (density only)", "models": ["monai-breast-density-inceptionv3"]},
    "PATH": {"name": "H&E lymph-node histopathology tiles", "models": ["monai-pathology-tumor-resnet18"]},
    "XR": {"name": "Other radiographs", "models": []},
    "US": {"name": "Ultrasound", "models": []},
    "PT": {"name": "PET", "models": []},
    "FUNDUS": {"name": "Retinal fundus photography", "models": []},
    "OCT": {"name": "Retinal OCT", "models": []},
    "DERM": {"name": "Dermatology / dermoscopy", "models": []},
    "ENDO": {"name": "Endoscopy", "models": []},
    "MICRO": {"name": "Haematology microscopy", "models": []},
    "OTHER": {"name": "Other", "models": []},
}
