"""Curated, modality-specific reference descriptions of the abnormality types MedVision's models output.

These texts explain what a finding type *means* on that imaging modality; they never describe a specific
patient. Every entry cites published sources whose identifiers were checked against PubMed (PMID) or the
publisher's page when the description was written. Patient-specific facts (location, size, score) come only
from model outputs and are shown separately by the UI.
"""

from __future__ import annotations

REFS = {
    "fleischner_glossary": {
        "citation": "Hansell DM et al. Fleischner Society: glossary of terms for thoracic imaging. "
        "Radiology 2008;246(3):697-722.",
        "pmid": "18195376",
    },
    "nachiappan_tb": {
        "citation": "Nachiappan AC et al. Pulmonary Tuberculosis: Role of Radiology in Diagnosis and Management. "
        "RadioGraphics 2017;37(1):52-72.",
        "pmid": "28076011",
    },
    "who_tb_screening": {
        "citation": "WHO consolidated guidelines on tuberculosis. Module 2: screening - systematic screening for "
        "tuberculosis disease. Geneva: World Health Organization; 2021.",
        "url": "https://www.who.int/publications/i/item/9789240022676",
    },
    "shenzhen_annotations": {
        "citation": "Yang F et al. Annotations of Lung Abnormalities in Shenzhen Chest X-ray Dataset for "
        "Computer-Aided Screening of Pulmonary Diseases. Data (Basel) 2022;7(7):95.",
        "pmid": "36381384",
    },
    "ctr_lvef": {
        "citation": "Philbin EF et al. The relationship between cardiothoracic ratio and left ventricular ejection "
        "fraction in congestive heart failure. Arch Intern Med 1998;158(5):501-6.",
        "pmid": "9508228",
    },
    "fleischner_2017": {
        "citation": "MacMahon H et al. Guidelines for Management of Incidental Pulmonary Nodules Detected on CT "
        "Images: From the Fleischner Society 2017. Radiology 2017;284(1):228-243.",
        "pmid": "28240562",
    },
    "who_cns_2021": {
        "citation": "Louis DN et al. The 2021 WHO Classification of Tumors of the Central Nervous System: a summary. "
        "Neuro Oncol 2021;23(8):1231-1251.",
        "pmid": "34185076",
    },
    "watts_meningioma": {
        "citation": "Watts J et al. Magnetic resonance imaging of meningiomas: a pictorial review. Insights Imaging "
        "2014;5(1):113-22.",
        "pmid": "24399610",
    },
    "cheng_2015": {
        "citation": "Cheng J et al. Enhanced Performance of Brain Tumor Classification via Tumor Region Augmentation "
        "and Partition. PLoS One 2015;10(10):e0140381.",
        "pmid": "26447861",
    },
    "brats": {
        "citation": "Menze BH et al. The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS). "
        "IEEE Trans Med Imaging 2015;34(10):1993-2024.",
        "pmid": "25494501",
    },
    "birads": {
        "citation": "American College of Radiology. ACR BI-RADS Atlas, 5th edition: Breast Imaging Reporting and "
        "Data System.",
        "url": "https://www.acr.org/Clinical-Resources/Clinical-Tools-and-Reference/Reporting-and-Data-Systems/BI-RADS",
    },
    "camelyon16": {
        "citation": "Ehteshami Bejnordi B et al. Diagnostic Assessment of Deep Learning Algorithms for Detection of "
        "Lymph Node Metastases in Women With Breast Cancer. JAMA 2017;318(22):2199-2210.",
        "pmid": "29234806",
    },
}

INFO: dict[str, dict] = {
    # ------------------------------------------------------------------ chest radiograph: diagnosis level
    "cxr:tb_pattern": {
        "title": "Tuberculosis-pattern abnormality (chest radiograph)",
        "definition": "A model-level judgement that the radiograph contains parenchymal or pleural abnormalities of "
        "the kind seen in pulmonary tuberculosis (TB), as labelled by radiologists in TB screening data.",
        "appearance": "Typical radiographic features of post-primary TB are patchy or confluent upper-zone "
        "opacities (apical and posterior segments of the upper lobes, superior segments of the lower lobes), "
        "cavitation, clustered nodules from endobronchial spread, and fibrotic scarring with volume loss; primary "
        "TB more often shows consolidation, hilar or mediastinal lymphadenopathy or a pleural effusion. Calcified "
        "nodules and apical pleural thickening usually reflect healed infection.",
        "significance": "Chest radiography with computer-aided detection is a WHO-endorsed screening and triage "
        "tool for TB in people aged 15 years and older; it is not diagnostic. A positive screen requires clinical "
        "assessment and microbiological confirmation (for example a WHO-recommended rapid molecular test). Many "
        "other diseases (pneumonia, malignancy, other infections, fibrosis) can produce the same radiographic "
        "patterns.",
        "refs": ["who_tb_screening", "nachiappan_tb", "shenzhen_annotations"],
    },
    "cxr:abnormal": {
        "title": "Abnormal chest radiograph",
        "definition": "The radiograph as a whole shows features that differ from a normal chest film, without a "
        "single specific pattern that could be named or outlined.",
        "appearance": "Changes in lung density, lung volume, the pleura or the heart and mediastinum that together "
        "make the film abnormal.",
        "significance": "A non-specific abnormal radiograph needs clinical correlation and, depending on the clinical "
        "question, comparison with previous films or further imaging such as CT.",
        "refs": ["fleischner_glossary"],
    },
    "cxr:indeterminate": {
        "title": "Indeterminate chest radiograph",
        "definition": "The film is neither clearly normal nor clearly abnormal: some features are borderline.",
        "appearance": "Subtle or equivocal changes in lung density or contour; outlined areas, when shown, are "
        "possible rather than definite abnormalities.",
        "significance": "Interpret together with symptoms and examination; comparison with prior films or repeat "
        "imaging can resolve an indeterminate result.",
        "refs": ["fleischner_glossary"],
    },
    # ------------------------------------------------------------------ chest radiograph: lesion groups
    "cxr:Consolidation / infiltrate": {
        "title": "Consolidation / infiltrate (airspace opacity)",
        "definition": "Consolidation is a homogeneous increase in lung opacity that obscures the margins of vessels "
        "and airway walls; an air bronchogram may be present. 'Infiltrate' is a less specific term for an "
        "ill-defined parenchymal opacity (the Fleischner glossary discourages it).",
        "appearance": "On a frontal radiograph: an area of increased whiteness within the lung field, ranging from "
        "small ill-defined patches to confluent lobar or segmental opacity.",
        "significance": "Airspace opacity means the alveoli contain fluid, pus, blood, cells or protein. Causes include "
        "pneumonia, TB, haemorrhage, oedema and tumour; the radiograph alone cannot distinguish them.",
        "refs": ["fleischner_glossary", "nachiappan_tb"],
    },
    "cxr:Nodule(s)": {
        "title": "Pulmonary nodule(s)",
        "definition": "A rounded or irregular opacity, well or poorly defined, measuring up to 3 cm in diameter. "
        "Clustered nodules are several small nodules close together (2-5 mm apart in the reference annotations).",
        "appearance": "A focal round density within the lung field; small or faint nodules are easily obscured by "
        "ribs and vessels on radiographs.",
        "significance": "Nodules have many causes (granuloma, infection, benign or malignant tumour). Clustered "
        "nodules in TB suggest endobronchial spread of active disease. Characterisation usually needs CT.",
        "refs": ["fleischner_glossary", "nachiappan_tb"],
    },
    "cxr:Calcification": {
        "title": "Calcification (calcified nodule / granuloma)",
        "definition": "A very dense, often sharply marginated focus of calcium within the lung, lymph nodes or "
        "pleura.",
        "appearance": "Bright (bone-like) density; calcified granulomas are typically small and well defined.",
        "significance": "Calcified nodules and lymph nodes usually represent healed granulomatous infection, "
        "including prior TB (e.g. Ghon focus / Ranke complex). They do not by themselves indicate active disease.",
        "refs": ["fleischner_glossary", "nachiappan_tb"],
    },
    "cxr:Cavity": {
        "title": "Cavity",
        "definition": "A gas-filled space, seen as a lucency, within an area of consolidation, a mass or a nodule.",
        "appearance": "A dark (air-containing) region with a surrounding wall of variable thickness, sometimes with "
        "an air-fluid level.",
        "significance": "Cavitation is a hallmark of post-primary TB and is associated with high bacillary load and "
        "infectiousness; it also occurs in other infections (e.g. abscess, fungal), cancer and vasculitis.",
        "refs": ["fleischner_glossary", "nachiappan_tb"],
    },
    "cxr:Pleural effusion": {
        "title": "Pleural effusion",
        "definition": "Fluid in the pleural space.",
        "appearance": "On an erect frontal radiograph: blunting of the costophrenic angle and a meniscus-shaped "
        "opacity at the lung base; large effusions opacify the lower hemithorax.",
        "significance": "Effusions have many causes (heart failure, infection, malignancy, TB pleuritis). Tuberculous "
        "pleural effusion is typically unilateral. Diagnosis of the cause usually requires clinical assessment and "
        "often pleural fluid analysis.",
        "refs": ["fleischner_glossary", "nachiappan_tb"],
    },
    "cxr:Pleural thickening": {
        "title": "Pleural thickening (incl. apical cap)",
        "definition": "Thickening of the pleura; an apical cap is a curved soft-tissue density at the lung apex.",
        "appearance": "A band of soft-tissue density along the chest wall or at the apex, sometimes with blunting of "
        "the costophrenic angle.",
        "significance": "Often a sequel of prior pleural inflammation or infection (including healed TB); it can "
        "also be seen with asbestos exposure or malignancy.",
        "refs": ["fleischner_glossary", "nachiappan_tb"],
    },
    "cxr:Fibrotic / linear opacity": {
        "title": "Fibrotic / linear opacity",
        "definition": "Linear or band-like opacities, reticulation and architectural distortion indicating scarring, "
        "sometimes with retraction of the hilum, fissures or trachea.",
        "appearance": "Thin lines or coarse strands, usually with volume loss of the affected zone.",
        "significance": "Upper-zone fibrosis with volume loss is typical of old (healed) TB; activity cannot be judged "
        "from fibrosis alone, and comparison with prior images is valuable.",
        "refs": ["fleischner_glossary", "nachiappan_tb"],
    },
    "cxr:heart_silhouette": {
        "title": "Cardiac silhouette (cardiothoracic ratio)",
        "definition": "The cardiothoracic ratio (CTR) is the maximal horizontal cardiac width divided by the maximal "
        "horizontal thoracic width on a frontal radiograph.",
        "appearance": "A CTR above 0.50 on a PA film is the conventional threshold for an enlarged cardiac silhouette.",
        "significance": "An enlarged silhouette can reflect cardiomegaly or pericardial effusion; AP or supine films, "
        "poor inspiration and rotation exaggerate it. The CTR correlates only moderately with cardiac function.",
        "refs": ["ctr_lvef"],
    },
    # ------------------------------------------------------------------ chest CT
    "ct:nodule": {
        "title": "Pulmonary nodule (CT)",
        "definition": "A rounded or irregular opacity up to 3 cm in diameter on CT.",
        "appearance": "Solid nodules obscure the underlying lung; sub-solid (part-solid or ground-glass) nodules "
        "do not completely. The detector reports a 3D box; size is approximated from the box.",
        "significance": "Management of incidental nodules depends on size, solid or sub-solid type, number, and "
        "patient risk factors (Fleischner Society 2017). The detection model does not characterise nodule type.",
        "refs": ["fleischner_2017", "fleischner_glossary"],
    },
    # ------------------------------------------------------------------ brain MRI (single image)
    "mr:brain_tumour": {
        "title": "Brain tumour (intracranial mass)",
        "definition": "An abnormal growth of cells inside the skull, arising from the brain, its coverings "
        "(meninges), the pituitary region or spread from elsewhere (metastasis).",
        "appearance": "On MRI a mass that differs in signal from normal brain, may enhance after contrast, and may "
        "displace or compress neighbouring structures.",
        "significance": "A suspected brain tumour needs prompt specialist assessment with complete multi-sequence "
        "MRI; the type and grade are established by imaging review and usually tissue diagnosis.",
        "refs": ["who_cns_2021", "cheng_2015"],
    },
    "mr:meningioma": {
        "title": "Meningioma",
        "definition": "A usually slow-growing tumour arising from the meninges (the membranes covering the brain); "
        "most are benign (CNS WHO grade 1).",
        "appearance": "Typically an extra-axial, well-circumscribed, dural-based mass that enhances strongly and "
        "uniformly after contrast, sometimes with a 'dural tail'.",
        "significance": "Small asymptomatic meningiomas are often monitored with MRI; symptomatic or growing tumours "
        "are treated with surgery and/or radiotherapy. Specialist review confirms the diagnosis.",
        "refs": ["watts_meningioma", "who_cns_2021"],
    },
    "mr:glioma": {
        "title": "Glioma",
        "definition": "A tumour arising from glial cells within the brain tissue itself (intra-axial); ranges from "
        "low-grade to high-grade (e.g. glioblastoma) under the WHO classification.",
        "appearance": "An intra-axial mass, often with irregular margins; higher-grade gliomas typically show "
        "heterogeneous or ring enhancement, necrosis and surrounding oedema.",
        "significance": "Suspected glioma needs urgent neuro-oncology assessment; diagnosis and grade are established "
        "by tissue (histology and molecular markers).",
        "refs": ["who_cns_2021", "cheng_2015"],
    },
    "mr:pituitary": {
        "title": "Pituitary tumour",
        "definition": "A tumour of the pituitary gland in the sella turcica, most often a benign pituitary adenoma "
        "(pituitary neuroendocrine tumour).",
        "appearance": "A mass in or above the sella, best seen on sagittal and coronal images; large tumours may "
        "extend upwards towards the optic chiasm.",
        "significance": "Assessment includes hormone testing and, for larger tumours, visual field examination; "
        "management ranges from monitoring and medication to surgery.",
        "refs": ["who_cns_2021", "cheng_2015"],
    },
    # ------------------------------------------------------------------ brain MRI (BraTS definitions)
    "mr:Enhancing tumour": {
        "title": "Enhancing tumour",
        "definition": "Tumour tissue that is hyperintense on post-contrast T1 relative to native T1 and normal white "
        "matter.",
        "appearance": "Bright rim or nodular enhancement on T1c, often around a necrotic centre.",
        "significance": "Enhancement indicates blood-brain barrier disruption and is used to assess high-grade "
        "glioma extent; it is not specific to tumour (treatment effects and other lesions also enhance).",
        "refs": ["brats"],
    },
    "mr:Necrotic / non-enhancing core": {
        "title": "Necrotic / non-enhancing tumour core",
        "definition": "Non-enhancing tumour and necrosis within the tumour core.",
        "appearance": "Hypointense centre on T1c within the enhancing rim.",
        "significance": "Necrosis is a feature associated with high-grade glioma.",
        "refs": ["brats"],
    },
    "mr:Peritumoural oedema": {
        "title": "Peritumoural oedema / infiltration",
        "definition": "Abnormal FLAIR/T2 hyperintensity surrounding the tumour core.",
        "appearance": "Bright signal on FLAIR extending into the surrounding white matter.",
        "significance": "Represents vasogenic oedema and may contain infiltrating tumour cells; contributes to mass "
        "effect.",
        "refs": ["brats"],
    },
    # ------------------------------------------------------------------ mammography
    "mg:density": {
        "title": "Breast density (BI-RADS)",
        "definition": "The proportion of fibroglandular tissue: A almost entirely fatty, B scattered fibroglandular "
        "densities, C heterogeneously dense, D extremely dense.",
        "appearance": "Density is a property of the whole breast, so it has no lesion location.",
        "significance": "Dense tissue can mask cancers and is an independent risk factor; density is not a cancer "
        "finding.",
        "refs": ["birads"],
    },
    # ------------------------------------------------------------------ histopathology
    "path:metastasis": {
        "title": "Metastatic carcinoma in lymph-node tissue",
        "definition": "Tumour cells from a primary cancer (in the reference data, breast cancer) within lymph-node "
        "tissue on H&E.",
        "appearance": "Clusters of atypical epithelial cells displacing normal lymphoid tissue.",
        "significance": "Nodal metastasis affects staging and treatment; tile-level model output must be confirmed by "
        "a pathologist on the original slide.",
        "refs": ["camelyon16"],
    },
}


def get(key: str) -> dict | None:
    entry = INFO.get(key)
    if entry is None:
        return None
    refs = []
    for r in entry["refs"]:
        ref = dict(REFS[r])
        ref["url"] = ref.get("url") or f"https://pubmed.ncbi.nlm.nih.gov/{ref['pmid']}/"
        refs.append(ref)
    return {"key": key, **{k: v for k, v in entry.items() if k != "refs"}, "references": refs}
