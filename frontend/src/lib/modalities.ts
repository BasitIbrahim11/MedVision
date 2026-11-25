/**
 * Imaging modalities. Radiographs (X-ray) are ONE category: chest radiographs are analysed by the validated chest
 * models (code CXR); radiographs of any other body region (code XR) are stored, viewed and described, without
 * diagnostic claims. The upload form asks for the body region and the server picks the code.
 */
export const MODALITIES: { code: string; name: string; group: string }[] = [
  { code: "CXR", name: "Chest Radiograph (Chest X-ray)", group: "Radiograph (X-ray)" },
  { code: "XR", name: "Radiograph (X-ray), other body regions", group: "Radiograph (X-ray)" },
  { code: "CT", name: "Computed Tomography (CT)", group: "Cross-sectional" },
  { code: "MR", name: "Magnetic Resonance Imaging (MRI)", group: "Cross-sectional" },
  { code: "PT", name: "Positron Emission Tomography (PET)", group: "Cross-sectional" },
  { code: "MG", name: "Mammography (MG)", group: "Other imaging" },
  { code: "US", name: "Ultrasonography (US)", group: "Other imaging" },
  { code: "PATH", name: "Histopathology (H&E)", group: "Microscopy and photography" },
  { code: "MICRO", name: "Microscopy (blood films, malaria)", group: "Microscopy and photography" },
  { code: "FUNDUS", name: "Retinal Fundus Photography", group: "Microscopy and photography" },
  { code: "OCT", name: "Optical Coherence Tomography (OCT)", group: "Microscopy and photography" },
  { code: "DERM", name: "Dermoscopy (skin lesions)", group: "Microscopy and photography" },
  { code: "ENDO", name: "Endoscopy (gastrointestinal)", group: "Microscopy and photography" },
  { code: "OTHER", name: "Unclassified", group: "Other imaging" },
];
/** A chart identity: one of the 7 validated hues (globals.css --cat-1..7), solid or with a stripe texture, so 14
 * identities stay distinguishable (7 hues are the most that pass the all-pairs checks in both themes). */
export interface Swatch {
  color: string;
  striped: boolean;
}
export const NEUTRAL_SWATCH: Swatch = { color: "var(--as-neutral)", striped: false };
const swatch = (slot: number, striped = false): Swatch => ({ color: `var(--cat-${slot})`, striped });
/* Fixed per modality, so a modality has the same colour in every chart, whatever else is present. Radiographs share
 * blue (chest solid, other regions striped); the seven most frequent modalities are solid. */
const MODALITY_SWATCH: Record<string, Swatch> = {
  CXR: swatch(5),
  CT: swatch(2),
  MR: swatch(6),
  PT: swatch(1),
  MG: swatch(7),
  US: swatch(3),
  PATH: swatch(4),
  XR: swatch(5, true),
  MICRO: swatch(1, true),
  FUNDUS: swatch(2, true),
  OCT: swatch(3, true),
  DERM: swatch(7, true),
  ENDO: swatch(6, true),
};
export function modalitySwatch(code: string): Swatch {
  return MODALITY_SWATCH[code] ?? NEUTRAL_SWATCH;
}
/** Findings chart: its own order of the hues (most frequent finding first), solid then striped; beyond 14 findings
 * the rest share the neutral swatch (each still listed with its count in the legend). */
const FINDING_ORDER = [7, 3, 5, 1, 4, 6, 2];
export function findingSwatches(n: number): Swatch[] {
  return Array.from({ length: n }, (_, i) => (i < 14 ? swatch(FINDING_ORDER[i % 7], i >= 7) : NEUTRAL_SWATCH));
}
export const MODALITY_GROUPS = [...new Set(MODALITIES.map((m) => m.group))];
export const MODALITY_NAME = new Map(MODALITIES.map((m) => [m.code, m.name]));
/** Complete, human-readable modality name (the one naming source for filters, legends, pickers and badges). */
export function modalityName(code: string | null | undefined): string {
  return (code && MODALITY_NAME.get(code)) || code || "Unclassified";
}
/** Modalities with at least one diagnostic workflow. Whether a given study is covered also depends on its body part
 * or specimen (e.g. ultrasound: breast only) - the API reports that per study as `study.diagnosis.supported`. */
export const SUPPORTED = new Set(["CXR", "CT", "MR", "PT", "MG", "PATH", "MICRO", "ENDO", "DERM", "OCT", "US"]);
/** Specimen / sample type for microscopy and histopathology (cells and specimens are not anatomical body parts). */
export const SPECIMENS = [
  "Peripheral blood smear",
  "Red blood cells",
  "White blood cells",
  "Platelets",
  "Malaria blood smear",
  "Bone marrow",
  "Tissue section",
  "Cytology",
  "Histopathology slide",
  "Urine microscopy",
  "Other microscopic specimen",
];
export const SPECIMEN_MODALITIES = new Set(["MICRO", "PATH"]);
/** What the diagnostic analysis covers for each modality (mirrors backend pipeline/routing). */
export const SUPPORT_SCOPE: Record<string, string> = {
  CXR: "Frontal chest radiographs.",
  CT: "Chest CT volumes (lung nodules).",
  MR: "Brain MRI: single images or four-sequence volumes.",
  MG: "Breast density and breast masses (outlined; benign or malignant is not decided). Calcifications are not assessed.",
  PT: "Whole-body FDG PET volumes (DICOM series or NIfTI): tracer-avid lesions outlined in 3D; malignancy and stage are not decided. A single 2D PET image is described only.",
  US: "Breast ultrasound only: set the body part to Breast.",
  PATH: "Breast, lung, colon or lymph-node tissue: set the body part to the tissue shown.",
  MICRO: "Peripheral blood films (cell detection and white-cell type) and malaria (single red cells or thin films): set the specimen type (red-cell images are checked for malaria parasites).",
  ENDO: "Gastrointestinal endoscopy frames.",
  DERM: "Dermoscopic images of skin lesions.",
  OCT: "Macular OCT B-scans.",
};
/** Filter value covering every radiograph (CXR + XR). */
export const RADIOGRAPH_FILTER = "XR*";
export const RADIOGRAPH_CODES = new Set(["CXR", "XR"]);
/** Body regions offered for radiographs; "Chest" routes the image to the chest models. */
export const RADIOGRAPH_REGIONS = [
  "Chest",
  "Lungs",
  "Abdomen",
  "Skull / head",
  "Cervical spine",
  "Thoracic spine",
  "Lumbar spine",
  "Pelvis / hip",
  "Shoulder",
  "Elbow",
  "Hand / wrist",
  "Knee",
  "Foot / ankle",
  "Long bone",
  "Dental",
  "Other",
];

export function modalityMatches(code: string, filter: string) {
  if (!filter) return true;
  if (filter === RADIOGRAPH_FILTER) return RADIOGRAPH_CODES.has(code);
  return code === filter;
}

/** Anatomical regions for the body-part field; modality-specific regions are offered first. */
export const BODY_PARTS = [
  "Brain", "Head", "Neck", "Chest", "Lungs", "Heart", "Abdomen", "Pelvis", "Spine", "Cervical spine", "Thoracic spine",
  "Lumbar spine", "Shoulder", "Arm", "Elbow", "Hand / wrist", "Hip", "Knee", "Leg", "Foot / ankle", "Breast", "Eye",
  "Skin", "Dental",
]; // prettier-ignore
export const BODY_PARTS_BY_MODALITY: Record<string, string[]> = {
  CXR: ["Chest", "Lungs", "Heart"],
  XR: RADIOGRAPH_REGIONS.filter((r) => r !== "Other"),
  CT: ["Chest", "Lungs", "Head", "Brain", "Abdomen", "Pelvis", "Spine", "Neck"],
  MR: ["Brain", "Head", "Spine", "Cervical spine", "Lumbar spine", "Knee", "Shoulder", "Hip", "Abdomen", "Pelvis"],
  MG: ["Breast"],
  US: ["Abdomen", "Pelvis", "Neck", "Heart", "Breast", "Leg"],
  PT: ["Chest", "Abdomen", "Brain", "Head"],
  FUNDUS: ["Eye"],
  OCT: ["Eye"],
  DERM: ["Skin"],
  ENDO: ["Oesophagus", "Stomach", "Colon", "Rectum", "Small bowel"],
  PATH: ["Breast", "Lungs", "Colon", "Lymph node"],
  MICRO: ["Blood"],
};
export const OTHER_BODY_PART = "Other";

export function bodyPartOptions(modality: string): string[] {
  const first = BODY_PARTS_BY_MODALITY[modality] ?? [];
  return [...first, ...BODY_PARTS.filter((b) => !first.includes(b)), OTHER_BODY_PART];
}
