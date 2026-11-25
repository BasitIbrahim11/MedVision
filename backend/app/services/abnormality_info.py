"""Curated, modality-specific reference descriptions of the abnormality types MedVision's models output.

These texts explain what a finding type *means* on that imaging modality; they never describe a specific
patient. Every entry cites published sources whose identifiers were checked against PubMed (PMID) or the
publisher's page when the description was written. Patient-specific facts (location, size, score) come only
from model outputs and are shown separately by the UI.
"""

from __future__ import annotations

REFS = {
    "mplus_pneumonia": {
        "citation": "MedlinePlus: Pneumonia. U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/pneumonia.html",
    },
    "mplus_collapsed_lung": {
        "citation": "MedlinePlus: Collapsed Lung (pneumothorax and atelectasis). U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/collapsedlung.html",
    },
    "mplus_pleural": {
        "citation": "MedlinePlus: Pleural Disorders. U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/pleuraldisorders.html",
    },
    "mplus_heart_failure": {
        "citation": "MedlinePlus: Heart Failure. U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/heartfailure.html",
    },
    "mplus_lung_cancer": {
        "citation": "MedlinePlus: Lung Cancer. U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/lungcancer.html",
    },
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
    # ---------------------------------------------------------------- specialist modalities (round 10)
    "mplus_malaria": {
        "citation": "MedlinePlus: Malaria. U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/malaria.html",
    },
    "who_malaria": {
        "citation": "WHO guidelines for malaria. Geneva: World Health Organization (living guideline).",
        "url": "https://www.who.int/publications/i/item/guidelines-for-malaria",
    },
    "rajaraman_2018": {
        "citation": "Rajaraman S et al. Pre-trained convolutional neural networks as feature extractors toward improved malaria parasite detection in thin blood smear images. PeerJ 2018;6:e4568.",
        "pmid": "29682411",
    },
    "ljosa_2012": {
        "citation": "Ljosa V et al. Annotated high-throughput microscopy image sets for validation. Nat Methods 2012;9(7):637.",
        "pmid": "22743765",
    },
    "mplus_cbc": {
        "citation": "MedlinePlus Lab Tests: Complete Blood Count (CBC). U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/lab-tests/complete-blood-count-cbc/",
    },
    "mplus_diff": {
        "citation": "MedlinePlus Lab Tests: Blood Differential. U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/lab-tests/blood-differential/",
    },
    "acevedo_2020": {
        "citation": "Acevedo A et al. A dataset of microscopic peripheral blood cell images for development of automatic recognition systems. Data Brief 2020;30:105474.",
        "pmid": "32346559",
    },
    "mplus_colonic_polyps": {
        "citation": "MedlinePlus: Colonic Polyps. U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/colonicpolyps.html",
    },
    "mplus_gerd": {
        "citation": "MedlinePlus: GERD (gastroesophageal reflux disease). U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/gerd.html",
    },
    "mplus_esophagus": {
        "citation": "MedlinePlus: Esophagus Disorders. U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/esophagusdisorders.html",
    },
    "mplus_uc": {
        "citation": "MedlinePlus: Ulcerative Colitis. U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/ulcerativecolitis.html",
    },
    "mplus_colonoscopy": {
        "citation": "MedlinePlus: Colonoscopy. U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/colonoscopy.html",
    },
    "hyperkvasir": {
        "citation": "Borgli H et al. HyperKvasir, a comprehensive multi-class image and video dataset for gastrointestinal endoscopy. Sci Data 2020;7:283.",
        "pmid": "32859981",
    },
    "kvasir_seg": {
        "citation": "Jha D et al. Kvasir-SEG: A Segmented Polyp Dataset. MultiMedia Modeling (MMM) 2020, LNCS 11962:451-462.",
        "url": "https://doi.org/10.1007/978-3-030-37734-2_37",
    },
    "mplus_melanoma": {
        "citation": "MedlinePlus: Melanoma. U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/melanoma.html",
    },
    "mplus_skin_cancer": {
        "citation": "MedlinePlus: Skin Cancer. U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/skincancer.html",
    },
    "mplus_moles": {
        "citation": "MedlinePlus: Moles. U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/moles.html",
    },
    "mplus_skin_conditions": {
        "citation": "MedlinePlus: Skin Conditions. U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/skinconditions.html",
    },
    "ham10000": {
        "citation": "Tschandl P et al. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Sci Data 2018;5:180161.",
        "pmid": "30106392",
    },
    "tschandl_2020": {
        "citation": "Tschandl P et al. Human-computer collaboration for skin cancer recognition. Nat Med 2020;26(8):1229-1234.",
        "pmid": "32572267",
    },
    "mplus_amd": {
        "citation": "MedlinePlus: Macular Degeneration. U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/maculardegeneration.html",
    },
    "mplus_diabetic_eye": {
        "citation": "MedlinePlus: Diabetic Eye Problems. U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/diabeticeyeproblems.html",
    },
    "kermany_2018": {
        "citation": "Kermany DS et al. Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. Cell 2018;172(5):1122-1131.",
        "pmid": "29474911",
    },
    "mplus_breast_cancer": {
        "citation": "MedlinePlus: Breast Cancer. U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/breastcancer.html",
    },
    "mplus_breast_diseases": {
        "citation": "MedlinePlus: Breast Diseases. U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/breastdiseases.html",
    },
    "breakhis": {
        "citation": "Spanhol FA et al. A Dataset for Breast Cancer Histopathological Image Classification. IEEE Trans Biomed Eng 2016;63(7):1455-62.",
        "pmid": "26540668",
    },
    "busi": {
        "citation": "Al-Dhabyani W et al. Dataset of breast ultrasound images. Data Brief 2020;28:104863.",
        "pmid": "31867417",
    },
    "cbis_ddsm": {
        "citation": "Lee RS et al. A curated mammography data set for use in computer-aided detection and diagnosis research. Sci Data 2017;4:170177.",
        "pmid": "29257132",
    },
    "autopet": {
        "citation": "Gatidis S et al. A whole-body FDG-PET/CT dataset with manually annotated tumor lesions. Sci Data 2022;9:601 (TCIA FDG-PET-CT-Lesions).",
        "url": "https://www.cancerimagingarchive.net/collection/fdg-pet-ct-lesions/",
    },
    "mplus_pet": {
        "citation": "MedlinePlus: PET scan. U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/ency/article/003827.htm",
    },
    "mplus_mammography": {
        "citation": "MedlinePlus: Mammography. U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/mammography.html",
    },
    "mplus_colorectal_cancer": {
        "citation": "MedlinePlus: Colorectal Cancer. U.S. National Library of Medicine.",
        "url": "https://medlineplus.gov/colorectalcancer.html",
    },
    "lc25000": {
        "citation": "Borkowski AA et al. Lung and Colon Cancer Histopathological Image Dataset (LC25000). arXiv:1912.12142 (2019).",
        "url": "https://arxiv.org/abs/1912.12142",
    },
}

INFO: dict[str, dict] = {
    # disease-specific chest radiograph findings (services: ai/cxr_disease.py)
    "cxr:disease:consolidation": {
        "title": "Airspace consolidation (possible pneumonia)",
        "definition": "Air in the small air spaces of the lung is replaced by fluid, pus, blood or cells, so that part of "
        "the lung looks dense (white) on the radiograph.",
        "appearance": "A region of increased opacity that obscures the vessels within it, sometimes with air bronchograms "
        "(air-filled bronchi visible inside the opacity); it may be patchy or involve a whole lobe.",
        "significance": "Most often caused by infection (bacterial or viral pneumonia), but oedema, haemorrhage, "
        "aspiration and tumour can look similar; the clinical picture and examination decide.",
        "refs": ["fleischner_glossary", "mplus_pneumonia"],
    },
    "cxr:disease:pneumothorax": {
        "title": "Pneumothorax",
        "definition": "Air in the pleural space between the lung and the chest wall, which lets the lung partly collapse.",
        "appearance": "A thin white line of the lung edge (visceral pleura) with no lung markings beyond it; a large "
        "pneumothorax can shift the mediastinum away from the affected side.",
        "significance": "Can cause breathlessness and chest pain; a large or tension pneumothorax is a medical emergency "
        "that needs immediate assessment.",
        "refs": ["fleischner_glossary", "mplus_collapsed_lung"],
    },
    "cxr:disease:effusion": {
        "title": "Pleural effusion",
        "definition": "Fluid collecting in the pleural space around the lung.",
        "appearance": "Blunting of the costophrenic angle and a dense area at the lung base with a curved upper edge "
        "(meniscus); larger effusions hide more of the lung.",
        "significance": "Common in heart failure, infection, cancer and other conditions; the cause is found from the "
        "clinical picture and, if needed, ultrasound or sampling of the fluid.",
        "refs": ["fleischner_glossary", "mplus_pleural"],
    },
    "cxr:disease:edema": {
        "title": "Pulmonary oedema",
        "definition": "Excess fluid in the lung tissue and air spaces.",
        "appearance": "Hazy, often symmetrical opacity around both hila, thickened interstitial lines (Kerley B lines) "
        "and sometimes pleural effusions and an enlarged heart.",
        "significance": "Most often due to heart failure; other causes include kidney failure and acute lung injury. It "
        "needs prompt clinical assessment.",
        "refs": ["fleischner_glossary", "mplus_heart_failure"],
    },
    "cxr:disease:atelectasis": {
        "title": "Atelectasis",
        "definition": "Reduced inflation of part of the lung, so that it collapses partly or completely.",
        "appearance": "A denser area of lung with loss of volume: displaced fissures, raised diaphragm or shift of the "
        "mediastinum towards it; often linear (plate-like) at the lung bases.",
        "significance": "Frequent after surgery, with shallow breathing or with airway blockage (mucus, tumour); "
        "persistent or lobar collapse needs explanation.",
        "refs": ["fleischner_glossary", "mplus_collapsed_lung"],
    },
    "cxr:disease:cardiomegaly": {
        "title": "Cardiomegaly (enlarged cardiac silhouette)",
        "definition": "The heart shadow is wider than normal, conventionally a cardiothoracic ratio above 0.5 on a "
        "posteroanterior (PA) film.",
        "appearance": "A broad cardiac silhouette relative to the chest; on AP or supine films the heart is magnified "
        "and can look enlarged without true enlargement.",
        "significance": "Can reflect heart failure, cardiomyopathy, valve disease or a pericardial effusion; "
        "echocardiography assesses the heart directly.",
        "refs": ["ctr_lvef", "mplus_heart_failure"],
    },
    "cxr:disease:nodule_mass": {
        "title": "Pulmonary nodule or mass",
        "definition": "A rounded opacity in the lung: a nodule is up to 3 cm across, a mass is larger.",
        "appearance": "A well- or ill-defined round or oval density surrounded by lung; it may be single or multiple.",
        "significance": "Causes range from old infection and benign lesions to lung cancer; comparison with earlier images "
        "and CT usually guide what to do.",
        "refs": ["fleischner_glossary", "fleischner_2017", "mplus_lung_cancer"],
    },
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
    # ------------------------------------------------------------------ specialist modalities (round 10)
    "micro:malaria_infected": {
        "title": "Malaria parasite-infected red blood cell",
        "definition": "A red blood cell containing Plasmodium parasites, the cause of malaria (transmitted by Anopheles mosquitoes).",
        "appearance": "On a Giemsa-stained thin film: purple-staining parasite chromatin with blue cytoplasm inside the red cell (ring forms, trophozoites, schizonts or gametocytes).",
        "significance": "Malaria - especially P. falciparum - can become severe within hours. Suspected malaria needs same-day confirmation (expert microscopy of thick and thin films or a rapid diagnostic test) and treatment.",
        "refs": ["mplus_malaria", "who_malaria", "rajaraman_2018"],
    },
    "micro:white_cell": {
        "title": "White blood cell",
        "definition": "White blood cells (leukocytes) defend the body against infection.",
        "appearance": "Larger than red cells, with a nucleus that stains purple on Wright or Giemsa films.",
        "significance": "Counting and typing many white cells (the differential) is part of the full blood count; one field does not give clinical values.",
        "refs": ["mplus_diff", "mplus_cbc"],
    },
    "micro:neutrophil": {
        "title": "Neutrophil",
        "definition": "The most common white blood cell and the first line of defence against bacteria.",
        "appearance": "A nucleus divided into 2-5 lobes and pale pink, finely granular cytoplasm.",
        "significance": "A normal cell type. High counts (neutrophilia) accompany bacterial infection or inflammation, low counts (neutropenia) raise infection risk - counts come from the full blood count, not from one cell.",
        "refs": ["mplus_diff", "acevedo_2020"],
    },
    "micro:lymphocyte": {
        "title": "Lymphocyte",
        "definition": "B and T cells of the adaptive immune system.",
        "appearance": "A small round cell with a large, dense, round nucleus and a thin rim of blue cytoplasm.",
        "significance": "A normal cell type; counts change with viral infections and some leukaemias and lymphomas, which are assessed with the full blood count and film review.",
        "refs": ["mplus_diff", "acevedo_2020"],
    },
    "micro:monocyte": {
        "title": "Monocyte",
        "definition": "The largest normal white blood cell; monocytes become macrophages in tissues.",
        "appearance": "A folded or kidney-shaped nucleus with grey-blue cytoplasm, sometimes containing vacuoles.",
        "significance": "A normal cell type; raised counts occur in chronic infection and inflammation and in some blood disorders.",
        "refs": ["mplus_diff", "acevedo_2020"],
    },
    "micro:eosinophil": {
        "title": "Eosinophil",
        "definition": "A white blood cell involved in allergic reactions and defence against parasites.",
        "appearance": "Usually a two-lobed nucleus and large orange-red granules.",
        "significance": "A normal cell type; raised counts (eosinophilia) occur with allergy, asthma, parasitic infection and some drug reactions.",
        "refs": ["mplus_diff", "acevedo_2020"],
    },
    "micro:basophil": {
        "title": "Basophil",
        "definition": "The least common white blood cell (under 1%), involved in allergic and inflammatory reactions.",
        "appearance": "Dense, dark purple-black granules that often hide the nucleus.",
        "significance": "A normal cell type; persistently raised counts can occur in some myeloproliferative disorders.",
        "refs": ["mplus_diff", "acevedo_2020"],
    },
    "micro:platelet": {
        "title": "Platelet",
        "definition": "Small cell fragments (thrombocytes) without a nucleus that start blood clotting.",
        "appearance": "Small (2-3 micrometre) purple, granular fragments between the red cells.",
        "significance": "The platelet number comes from the full blood count; clumped platelets on a film can make automated counts falsely low.",
        "refs": ["mplus_cbc", "acevedo_2020"],
    },
    "micro:erythroblast": {
        "title": "Nucleated red blood cell (erythroblast)",
        "definition": "A red blood cell precursor that still has its nucleus; normally confined to the bone marrow after the newborn period.",
        "appearance": "A round cell with a dense, round nucleus and red-blue cytoplasm.",
        "significance": "In adult peripheral blood it can indicate marrow stress or infiltration, severe anaemia or haemolysis, or hypoxia; it needs clinical correlation, the full blood count and review of the film.",
        "refs": ["mplus_cbc", "acevedo_2020"],
    },
    "micro:immature_granulocyte": {
        "title": "Immature granulocyte",
        "definition": "White-cell precursors (promyelocytes, myelocytes, metamyelocytes) normally found in the bone marrow.",
        "appearance": "Larger cells with a less segmented nucleus and granular cytoplasm.",
        "significance": "Can appear with severe infection or sepsis, inflammation, pregnancy, or bone-marrow disorders; a haematologist reviews the film together with the full blood count.",
        "refs": ["mplus_diff", "acevedo_2020"],
    },
    "endo:bowel_prep": {
        "title": "Inadequate bowel preparation",
        "definition": "Stool or residue covering the bowel lining during colonoscopy (Boston Bowel Preparation Scale 0-1).",
        "appearance": "Opaque brown residue or stool obscuring the mucosa.",
        "significance": "Polyps and other lesions can be missed; a repeat colonoscopy with better preparation may be needed.",
        "refs": ["hyperkvasir", "mplus_colonoscopy"],
    },
    "endo:esophagitis": {
        "title": "Oesophagitis",
        "definition": "Inflammation of the oesophageal lining, most often from acid reflux.",
        "appearance": "Red streaks or erosions (mucosal breaks) extending up from the gastro-oesophageal junction (Los Angeles grades A-D).",
        "significance": "Usually treated by acid suppression; severe grades need follow-up endoscopy.",
        "refs": ["mplus_gerd", "mplus_esophagus", "hyperkvasir"],
    },
    "endo:barretts": {
        "title": "Barrett's oesophagus pattern",
        "definition": "The lining of the lower oesophagus replaced by intestinal-type (columnar) cells after long-standing reflux.",
        "appearance": "Salmon-coloured tongues of mucosa extending above the gastro-oesophageal junction.",
        "significance": "Raises the risk of oesophageal adenocarcinoma; the diagnosis needs biopsies, followed by surveillance.",
        "refs": ["mplus_gerd", "hyperkvasir"],
    },
    "endo:polyp": {
        "title": "Polyp",
        "definition": "A growth of tissue projecting from the lining of the bowel.",
        "appearance": "A raised, rounded or flat area with a surface pattern or colour that differs from the surrounding mucosa.",
        "significance": "Adenomatous polyps can turn into colorectal cancer; polyps are usually removed during colonoscopy and examined under the microscope.",
        "refs": ["mplus_colonic_polyps", "hyperkvasir", "kvasir_seg"],
    },
    "endo:dyed_lifted_polyp": {
        "title": "Dye-lifted polyp",
        "definition": "A polyp raised by injection of dyed fluid under it, as the first step of endoscopic removal.",
        "appearance": "The polyp sits on a blue-tinted cushion of injected fluid.",
        "significance": "A procedural stage of polyp removal; the histology of the removed tissue decides follow-up.",
        "refs": ["hyperkvasir", "mplus_colonic_polyps"],
    },
    "endo:resection_margin": {
        "title": "Resection margin after polyp removal",
        "definition": "The site where a polyp was removed, usually after dyed submucosal injection.",
        "appearance": "A blue-stained mucosal defect.",
        "significance": "The margins are checked for residual polyp tissue; surveillance intervals depend on the polyp's histology.",
        "refs": ["hyperkvasir"],
    },
    "endo:ulcerative_colitis": {
        "title": "Ulcerative colitis pattern",
        "definition": "Chronic inflammatory bowel disease of the colon lining, spreading continuously from the rectum.",
        "appearance": "Red, swollen mucosa with loss of the normal vessel pattern, granularity, bleeding and ulcers (graded by the Mayo endoscopic score).",
        "significance": "The diagnosis is confirmed with biopsies; a gastroenterologist decides treatment according to extent and severity.",
        "refs": ["mplus_uc", "hyperkvasir"],
    },
    "derm:melanoma": {
        "title": "Melanoma",
        "definition": "A cancer arising from pigment cells (melanocytes) of the skin.",
        "appearance": "On dermoscopy: asymmetry of colours and structures, an atypical pigment network, irregular dots or globules, blue-white veil or regression structures.",
        "significance": "Early excision cures most melanomas; a suspected melanoma needs urgent assessment by a dermatologist.",
        "refs": ["mplus_melanoma", "ham10000"],
    },
    "derm:bcc": {
        "title": "Basal cell carcinoma",
        "definition": "The most common skin cancer; it grows slowly and rarely spreads.",
        "appearance": "Tree-like (arborising) vessels, blue-grey ovoid nests, leaf-like areas or ulceration, usually without a pigment network.",
        "significance": "Treated by excision or other local therapy after dermatologist assessment.",
        "refs": ["mplus_skin_cancer", "ham10000"],
    },
    "derm:akiec": {
        "title": "Actinic keratosis / intraepithelial carcinoma",
        "definition": "Sun-damage precancerous lesions (actinic keratosis) and squamous cell carcinoma in situ (Bowen's disease).",
        "appearance": "A scaly surface with a red pseudo-network ('strawberry' pattern) and dotted or glomerular vessels.",
        "significance": "Can progress to invasive squamous cell carcinoma; treatment or monitoring is decided by a dermatologist.",
        "refs": ["mplus_skin_cancer", "ham10000"],
    },
    "derm:nevus": {
        "title": "Melanocytic naevus (mole)",
        "definition": "A benign growth of pigment cells.",
        "appearance": "A symmetric, regular pigment network or globules with uniform colour.",
        "significance": "Benign; a change in size, shape or colour warrants review.",
        "refs": ["mplus_moles", "ham10000"],
    },
    "derm:bkl": {
        "title": "Benign keratosis-like lesion",
        "definition": "Seborrhoeic keratoses, solar lentigines and lichen planus-like keratoses.",
        "appearance": "Milia-like cysts, comedo-like openings, sharp borders or fingerprint-like structures.",
        "significance": "Benign, but some can resemble melanoma; uncertain lesions need dermatologist review.",
        "refs": ["mplus_skin_conditions", "ham10000"],
    },
    "derm:dermatofibroma": {
        "title": "Dermatofibroma",
        "definition": "A common benign fibrous nodule of the skin.",
        "appearance": "A central white scar-like patch with a delicate peripheral pigment network.",
        "significance": "Benign; no treatment is needed unless it is symptomatic or its nature is uncertain.",
        "refs": ["mplus_skin_conditions", "ham10000"],
    },
    "derm:vascular": {
        "title": "Vascular skin lesion",
        "definition": "Angiomas, angiokeratomas, pyogenic granulomas and haemorrhage.",
        "appearance": "Red, purple or blue lagoons (lacunae) separated by pale septa.",
        "significance": "Mostly benign; pyogenic granulomas bleed easily and are usually removed, and an amelanotic melanoma can look similar.",
        "refs": ["mplus_skin_conditions", "ham10000"],
    },
    "derm:lesion": {
        "title": "Skin lesion",
        "definition": "The area of skin that differs from its surroundings.",
        "appearance": "The outline marks the lesion border as segmented on the dermoscopic image.",
        "significance": "The outline supports measurement and follow-up comparison; the lesion type is given by the classification.",
        "refs": ["ham10000", "tschandl_2020"],
    },
    "oct:cnv": {
        "title": "Choroidal neovascularisation",
        "definition": "Abnormal new blood vessels growing from the choroid beneath the retina, typically in wet (neovascular) age-related macular degeneration.",
        "appearance": "On OCT: hyper-reflective material under the retina or retinal pigment epithelium with intraretinal or subretinal fluid and pigment epithelial detachment.",
        "significance": "Can cause rapid loss of central vision; prompt ophthalmology referral for anti-VEGF treatment is needed.",
        "refs": ["mplus_amd", "kermany_2018"],
    },
    "oct:dme": {
        "title": "Diabetic macular oedema",
        "definition": "Fluid collecting in the macula from leaking retinal vessels in diabetic retinopathy.",
        "appearance": "Thickened retina with dark (hypo-reflective) cyst-like intraretinal spaces.",
        "significance": "A major cause of vision loss in diabetes and treatable (anti-VEGF injections, laser); it needs ophthalmology referral.",
        "refs": ["mplus_diabetic_eye", "kermany_2018"],
    },
    "oct:drusen": {
        "title": "Drusen",
        "definition": "Yellow deposits between the retinal pigment epithelium and Bruch's membrane, a hallmark of early and intermediate age-related macular degeneration.",
        "appearance": "Dome-shaped elevations of the retinal pigment epithelium band.",
        "significance": "Larger drusen increase the risk of advanced macular degeneration; regular ophthalmic monitoring is advised.",
        "refs": ["mplus_amd", "kermany_2018"],
    },
    "path:breast_carcinoma": {
        "title": "Malignant breast tumour pattern (carcinoma)",
        "definition": "Breast tissue showing the pattern of a malignant epithelial tumour (carcinoma), such as invasive "
        "ductal, lobular, mucinous or papillary carcinoma.",
        "appearance": "Atypical epithelial cells in irregular nests, cords, glands or papillae infiltrating the stroma, "
        "with nuclear pleomorphism and loss of normal lobular architecture.",
        "significance": "Needs confirmation and typing by a pathologist on the whole specimen, with grading, hormone-"
        "receptor and HER2 testing and staging before treatment planning.",
        "refs": ["mplus_breast_cancer", "breakhis"],
    },
    "path:breast_benign": {
        "title": "Benign breast tumour pattern",
        "definition": "Breast tissue showing the pattern of a benign tumour or proliferation (e.g. fibroadenoma, "
        "adenosis, tubular adenoma, phyllodes tumour).",
        "appearance": "Well-organised glands and stroma with a preserved myoepithelial layer and no invasive growth.",
        "significance": "A pathologist confirms the type on the whole specimen; phyllodes tumours need complete excision "
        "and grading, other benign lesions follow imaging correlation.",
        "refs": ["mplus_breast_diseases", "breakhis"],
    },
    "path:breast_adenosis": {
        "title": "Adenosis",
        "definition": "A benign condition in which breast lobules contain more glands than usual.",
        "appearance": "Increased numbers of small acini with a preserved myoepithelial cell layer.",
        "significance": "Benign; sclerosing adenosis can mimic carcinoma on imaging and histology, so correlation with imaging matters.",
        "refs": ["mplus_breast_diseases", "breakhis"],
    },
    "path:fibroadenoma": {
        "title": "Fibroadenoma",
        "definition": "A common benign tumour of glandular and stromal breast tissue, most often in younger women.",
        "appearance": "A well-circumscribed proliferation of stroma compressing or surrounding ducts.",
        "significance": "Benign; follow-up or excision depends on size, growth and symptoms.",
        "refs": ["mplus_breast_diseases", "breakhis"],
    },
    "path:phyllodes": {
        "title": "Phyllodes tumour",
        "definition": "A fibroepithelial tumour with cellular stroma; graded benign, borderline or malignant.",
        "appearance": "Leaf-like fronds of hypercellular stroma lined by epithelium.",
        "significance": "Tends to recur locally and is treated by wide excision; the grade is assigned by the pathologist.",
        "refs": ["mplus_breast_diseases", "breakhis"],
    },
    "path:tubular_adenoma": {
        "title": "Tubular adenoma",
        "definition": "A rare benign breast tumour made of closely packed small tubules.",
        "appearance": "Tightly packed, uniform tubules with little stroma.",
        "significance": "Benign; excision is usually curative.",
        "refs": ["mplus_breast_diseases", "breakhis"],
    },
    "path:ductal_carcinoma": {
        "title": "Invasive ductal carcinoma",
        "definition": "Invasive breast carcinoma of no special type, the most common breast cancer.",
        "appearance": "Irregular nests, cords and glands of atypical cells infiltrating the stroma.",
        "significance": "Needs grading, hormone-receptor and HER2 testing and staging, followed by multidisciplinary treatment planning.",
        "refs": ["mplus_breast_cancer", "breakhis"],
    },
    "path:lobular_carcinoma": {
        "title": "Invasive lobular carcinoma",
        "definition": "The second most common type of invasive breast cancer.",
        "appearance": "Small, non-cohesive cells infiltrating in single-file lines.",
        "significance": "Often multifocal or bilateral and harder to see on imaging; staging and treatment planning follow.",
        "refs": ["mplus_breast_cancer", "breakhis"],
    },
    "path:mucinous_carcinoma": {
        "title": "Mucinous carcinoma",
        "definition": "An invasive breast carcinoma with tumour cells floating in pools of mucin.",
        "appearance": "Clusters of tumour cells within lakes of extracellular mucin.",
        "significance": "The pure type usually has a favourable prognosis; standard staging and receptor testing apply.",
        "refs": ["mplus_breast_cancer", "breakhis"],
    },
    "path:papillary_carcinoma": {
        "title": "Papillary carcinoma",
        "definition": "A breast carcinoma growing in finger-like (papillary) fronds.",
        "appearance": "Papillae with fibrovascular cores lined by malignant cells without a myoepithelial layer.",
        "significance": "Occurs in in-situ and invasive forms; the pathologist classifies it before staging and treatment.",
        "refs": ["mplus_breast_cancer", "breakhis"],
    },
    "path:lung_adenocarcinoma": {
        "title": "Lung adenocarcinoma",
        "definition": "The most common lung cancer, arising from glandular cells, often in the outer lung.",
        "appearance": "Malignant gland-forming growth (acinar, papillary, solid or lepidic patterns).",
        "significance": "Staging and molecular testing (e.g. EGFR, ALK) guide treatment, including targeted therapy.",
        "refs": ["mplus_lung_cancer", "lc25000"],
    },
    "path:lung_scc": {
        "title": "Lung squamous cell carcinoma",
        "definition": "A lung cancer arising from squamous cells of the airways, strongly linked to smoking and often central.",
        "appearance": "Sheets and nests of malignant cells with keratinisation (keratin pearls) and intercellular bridges.",
        "significance": "Staging guides treatment (surgery, chemotherapy, radiotherapy or immunotherapy).",
        "refs": ["mplus_lung_cancer", "lc25000"],
    },
    "path:colon_adenocarcinoma": {
        "title": "Colon adenocarcinoma",
        "definition": "The most common colorectal cancer, arising from the glandular lining of the bowel.",
        "appearance": "Irregular malignant glands invading the bowel wall, often with luminal necrosis.",
        "significance": "Staging (CT, lymph nodes) and mismatch-repair testing guide surgery and chemotherapy.",
        "refs": ["mplus_colorectal_cancer", "lc25000"],
    },
    "us:breast_benign": {
        "title": "Benign-appearing breast mass",
        "definition": "A breast mass with ultrasound features that usually indicate a benign cause (e.g. cyst or fibroadenoma).",
        "appearance": "Oval, circumscribed, wider-than-tall, homogeneous or fluid-filled (anechoic), often with posterior enhancement.",
        "significance": "Usually managed by follow-up as advised by the radiologist (often BI-RADS 2-3); biopsy if features are uncertain or the mass grows.",
        "refs": ["mplus_breast_diseases", "busi"],
    },
    "us:breast_malignant": {
        "title": "Breast mass suspicious for malignancy",
        "definition": "A breast mass with ultrasound features associated with cancer.",
        "appearance": "Irregular shape, angular or spiculated margins, taller-than-wide orientation, hypoechoic with posterior shadowing.",
        "significance": "Such features (typically BI-RADS 4-5) warrant tissue sampling (core biopsy) and prompt breast-clinic assessment.",
        "refs": ["mplus_breast_cancer", "busi"],
    },
    "mg:mass": {
        "title": "Breast mass",
        "definition": "A space-occupying lesion seen on two mammographic views; it may be benign (cyst, fibroadenoma) or malignant.",
        "appearance": "A rounded, oval or irregular density; margins range from circumscribed to obscured, indistinct or spiculated.",
        "significance": "Assessed by a radiologist with additional views and ultrasound (BI-RADS); suspicious masses are biopsied. The outline does not decide benign or malignant.",
        "refs": ["mplus_mammography", "mplus_breast_cancer", "cbis_ddsm"],
    },
    "pt:lesion": {
        "title": "Tracer-avid lesion (PET)",
        "definition": "A focal region where the PET tracer (FDG, a glucose analogue) accumulates more than in the surrounding tissue.",
        "appearance": "A bright, usually rounded focus or mass on the PET images, above the background uptake of the organ around it.",
        "significance": "Can be a tumour or metastasis, but also inflammation, infection or normal physiological uptake (brain, heart, kidneys, bladder, bowel, brown fat). A nuclear-medicine physician interprets it with the CT and the clinical history; biopsy confirms malignancy.",
        "refs": ["mplus_pet", "autopet"],
    },
    "mg:calcification": {
        "title": "Calcification cluster",
        "definition": "A group of small calcium deposits in the breast tissue, most of which are benign.",
        "appearance": "Bright punctate or linear specks; shape, size and distribution (clustered, linear, segmental) guide concern.",
        "significance": "Typically benign forms need no action; fine pleomorphic or linear branching clusters are assessed with magnification views and may need biopsy.",
        "refs": ["mplus_mammography", "mplus_breast_diseases", "cbis_ddsm"],
    },
    "us:breast_lesion": {
        "title": "Breast lesion",
        "definition": "The mass outlined on the ultrasound image.",
        "appearance": "The outline marks the lesion border as segmented on the image.",
        "significance": "The outline supports measurement and comparison; benign or suspicious appearance comes from the classification.",
        "refs": ["busi"],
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
