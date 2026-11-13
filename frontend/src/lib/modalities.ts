export const MODALITIES: { code: string; name: string }[] = [
  { code: "CXR", name: "Chest X-ray" },
  { code: "CT", name: "CT (chest)" },
  { code: "MR", name: "MRI (brain)" },
  { code: "MG", name: "Mammography" },
  { code: "PATH", name: "Histopathology (H&E tile)" },
  { code: "XR", name: "Other radiograph" },
  { code: "US", name: "Ultrasound" },
  { code: "PT", name: "PET" },
  { code: "FUNDUS", name: "Retinal fundus" },
  { code: "OCT", name: "Retinal OCT" },
  { code: "DERM", name: "Dermatology" },
  { code: "ENDO", name: "Endoscopy" },
  { code: "MICRO", name: "Microscopy (haematology)" },
  { code: "OTHER", name: "Other" },
];
export const SUPPORTED = new Set(["CXR", "CT", "MR", "MG", "PATH"]);
