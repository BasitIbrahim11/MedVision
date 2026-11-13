// Types mirror backend/app/schemas (pydantic). Keep in sync when the API changes.

export type Detail = "short" | "balanced" | "detailed";
export type EvidenceKind = "image" | "literature" | "guideline" | "unverified";
export type Strength = "high" | "moderate" | "low" | "insufficient";

export interface User {
  id: string;
  email: string;
  full_name: string;
  role: "admin" | "clinician" | "researcher";
  is_active: boolean;
  preferences: Record<string, unknown>;
  created_at: string;
  last_login_at: string | null;
}

export interface Series {
  id: string;
  label: string;
  source_format: string;
  ndim: number;
  shape: number[];
  spacing: number[];
  channels: number;
  meta: Record<string, unknown>;
  quality: { issues?: string[]; adequate?: boolean; method?: string; [k: string]: unknown };
  size_bytes: number;
  created_at: string;
}

export interface Study {
  id: string;
  owner_id: string;
  title: string;
  patient_ref: string;
  modality: string;
  modality_source: string;
  body_part: string;
  acquired_on: string;
  notes: string;
  created_at: string;
  series: Series[];
  warnings: string[];
}

export interface ImageLocator {
  analysis_id: string;
  series_id: string;
  finding_id?: string | null;
  localization_ids: string[];
  slice_index?: number | null;
  plane?: string | null;
}

export interface EvidenceItem {
  id: string;
  kind: EvidenceKind;
  title: string;
  source: string;
  source_type: string;
  url?: string | null;
  published?: string | null;
  excerpt: string;
  pmid?: string | null;
  publication_types: string[];
  locator?: ImageLocator | null;
  score?: number | null;
  strength: Strength;
  strength_basis: string;
  limitations: string[];
}

export interface ClaimCheck {
  text: string;
  cited: string[];
  invalid_citations: string[];
  support: "supported" | "weak" | "unsupported" | "not_required";
  similarity?: number | null;
}

export interface Verification {
  method: string;
  claims: ClaimCheck[];
  supported: number;
  weak: number;
  unsupported: number;
  removed_content: string[];
}

export interface GroundedAnswer {
  answer: string;
  detail: Detail;
  evidence: EvidenceItem[];
  verification: Verification;
  evidence_sufficiency: "sufficient" | "limited" | "insufficient";
  evidence_maturity: Record<string, number>;
  model: string;
  warnings: string[];
  runtime_ms: number;
}

export interface Localization {
  id: string;
  series_id: string;
  kind: "bbox" | "bbox3d" | "mask" | "heatmap";
  source: "detection" | "segmentation" | "patch_classification" | "attribution";
  label: string;
  model_id: string;
  score?: number | null;
  box?: number[] | null;
  storage_key?: string | null;
  labels?: Record<string, string> | null;
  colors?: Record<string, string> | null;
  slices?: number[] | null;
  description: string;
}

export interface Finding {
  id: string;
  label: string;
  category: string;
  status: "suspected" | "indeterminate" | "not_detected" | "present";
  score?: number | null;
  threshold?: number | null;
  score_semantics: string;
  calibrated: boolean;
  model_id: string;
  series_id: string;
  localization_ids: string[];
  location: string;
  location_basis: string;
  description: string;
  urgency?: "urgent" | "follow_up" | "routine" | null;
  urgency_basis: string;
  evidence_ids: string[];
  abnormality_ids?: string[];
  localization_note?: string;
  validation?: string;
  info_key?: string | null;
  primary?: boolean;
  exploratory?: boolean;
}

export interface Abnormality {
  id: string;
  finding_id: string;
  label: string;
  series_id: string;
  model_id: string;
  source: Localization["source"];
  localization_id: string;
  mask_value?: number | null;
  box?: number[] | null;
  slices?: number[] | null;
  location: string;
  location_basis: string;
  size: string;
  score?: number | null;
  metrics?: Record<string, number>;
  characteristics?: string;
  description: string;
  info_key?: string | null;
}

export interface AbnormalityInfo {
  key: string;
  title: string;
  definition: string;
  appearance: string;
  significance: string;
  references: { citation: string; url: string; pmid?: string }[];
}

export interface DiagnosisAbnormality extends Abnormality {
  localization: { kind: Localization["kind"] | null; source: Localization["source"] | null; label: string | null };
  info: AbnormalityInfo | null;
}

export type ReviewState = "confirmed" | "rejected" | "uncertain" | "pending";

export interface DiagnosisCard {
  id: string;
  finding_ids: string[];
  label: string;
  status: Finding["status"];
  state: ReviewState;
  confirmed: boolean;
  category: string;
  urgency: Finding["urgency"];
  urgency_basis: string;
  series_id: string;
  explanation: string;
  characteristics: string[];
  info: AbnormalityInfo | null;
  abnormalities: DiagnosisAbnormality[];
  main_abnormality_id: string | null;
  localization_note: string;
  /** administrators only (?technical=true) */
  review?: Review | null;
  technical?: {
    component: string;
    score: number | null;
    threshold: number | null;
    calibrated: boolean;
    score_semantics: string;
    validation: string;
    description: string;
  };
}

export type AssessmentCategory = "normal" | "indeterminate" | "abnormal" | "not_assessed";

export interface DiagnosisView {
  analysis_id: string;
  study: { id: string; title: string; modality: string; body_part: string };
  supported: boolean;
  unsupported_reason: string;
  outdated: boolean;
  assessment: { category: AssessmentCategory; summary: string };
  diagnoses: DiagnosisCard[];
  no_abnormality: boolean;
  summary: string;
  negatives: { label: string }[];
  measurements: Measurement[];
  warnings: string[];
}

export interface Measurement {
  name: string;
  value: number;
  unit: string;
  method: string;
  finding_id?: string | null;
  model_id: string;
}

export interface ModelRun {
  model_id: string;
  name: string;
  version: string;
  task: string;
  device: string;
  runtime_ms: number;
  peak_vram_mb?: number | null;
  series_ids: string[];
  config?: Record<string, unknown>;
  warnings: string[];
}

export interface AnalysisResult {
  pipeline_version: string;
  modality: {
    resolved: string;
    source: string;
    clip_ranking: [string, number][];
    clip_agrees: boolean | null;
    notes: string[];
  };
  supported: boolean;
  unsupported_reason: string;
  quality: Record<string, Series["quality"]>;
  models: ModelRun[];
  findings: Finding[];
  localizations: Localization[];
  abnormalities?: Abnormality[];
  measurements: Measurement[];
  evidence: EvidenceItem[];
  limitations: string[];
  warnings: string[];
  assessment?: {
    category: AssessmentCategory;
    summary: string;
    basis: string;
    probability?: number | null;
    model_id?: string | null;
  } | null;
  structures?: Structure[];
  observations?: string[];
  description?: string;
  quality_report?: { aspect: string; rating: "good" | "acceptable" | "limited"; text: string }[];
}

export interface Structure {
  id: string;
  name: string;
  series_id: string;
  localization_id: string;
  mask_value?: number | null;
  box?: number[] | null;
  slices?: number[] | null;
  description: string;
}

export interface Review {
  decision: "confirmed" | "rejected" | "uncertain";
  note: string;
  reviewer: string;
  reviewer_id: string;
  at: string;
}

export interface Analysis {
  id: string;
  study_id: string;
  owner_id: string;
  status: "queued" | "running" | "completed" | "failed";
  progress: string;
  error: string;
  /** null until the analysis has completed */
  result: AnalysisResult | null;
  reviews: Record<string, Review>;
  runtime_ms: number;
  created_at: string;
  completed_at: string | null;
}

export interface AnalysisSummary {
  id: string;
  study_id: string;
  status: Analysis["status"];
  created_at: string;
  completed_at: string | null;
  runtime_ms: number;
  study_title: string;
  modality: string;
  n_suspected: number;
  n_urgent: number;
  supported: boolean | null;
}

export interface SeriesInfo {
  id: string;
  ndim: number;
  shape: number[];
  spacing: number[];
  channels: number;
  window: { center: number; width: number };
  intensity_range: [number, number];
  modality: string;
  presets: Record<string, [number, number]>;
  planes: Record<string, { slices: number; display_shape: [number, number] }>;
}

export interface Box {
  id: string;
  rect: [number, number, number, number];
  label: string;
  score?: number | null;
  source: Localization["source"];
  finding_id?: string | null;
  status?: Finding["status"] | null;
}

export interface ReportSection {
  title: string;
  body: string;
  source: "deterministic" | "generated";
  table?: Record<string, string | number | null>[];
  /** [key, header] pairs; older reports omit it and use the default findings columns */
  columns?: [string, string][];
  empty?: string;
  urgent?: boolean;
}

export interface Report {
  id: string;
  analysis_id: string;
  detail: Detail;
  status: "queued" | "running" | "completed" | "failed";
  error: string;
  content: {
    title?: string;
    study_id?: string;
    detail?: Detail;
    generated_at?: string;
    disclaimer?: string;
    sections?: ReportSection[];
    evidence?: EvidenceItem[];
    verification?: Verification | null;
    sufficiency?: string;
    warnings?: string[];
    model?: string;
    review_status?: "draft" | "final";
    signed_by?: string;
    signed_at?: string;
  };
  created_at: string;
}

export interface AgentStep {
  key: string;
  label: string;
  status: "running" | "done" | "failed" | "needs_input";
  detail: string;
  start_s?: number;
  done_s?: number;
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  detail: Detail;
  status: "queued" | "running" | "completed" | "failed";
  payload: Partial<GroundedAnswer> & {
    question?: string;
    intent?: string;
    steps?: AgentStep[];
    artifacts?: { type: string; id: string; url: string; title: string }[];
    choices?: { study_id: string; title: string; date: string }[];
  };
  created_at: string;
}

export interface Conversation {
  id: string;
  kind: "assistant" | "image_qa" | "knowledge";
  analysis_id: string | null;
  study_id?: string | null;
  title: string;
  created_at: string;
  messages: Message[];
}

export interface ChangeRow {
  item: string;
  prior: number | null;
  current: number | null;
  delta: number | null;
  unit: string;
  change: string;
  trend: string;
  basis: string;
  percent_change?: number | null;
  evidence_id?: string;
  current_finding_id?: string;
  prior_finding_id?: string;
  current_abnormality_ids?: string[];
  prior_abnormality_ids?: string[];
  kind?: "quantitative" | "qualitative";
  prior_appearance?: string;
  current_appearance?: string;
}

export interface ComparisonPair {
  prior: string;
  current: string;
  changes: ChangeRow[];
  registration: Record<string, unknown> | null;
  difference_key?: string;
  aligned_prior_key?: string;
  current_series_id?: string;
  prior_series_id?: string;
  slice_correspondence?: number[];
  warnings: string[];
}

export interface Comparison {
  id: string;
  analysis_ids: string[];
  status: "queued" | "running" | "completed" | "failed";
  error: string;
  result: {
    analyses?: { id: string; study_id: string; title: string; modality: string; acquired_on: string; created_at: string }[];
    comparable?: boolean;
    reason?: string;
    pairs?: ComparisonPair[];
    timeline?: Record<string, { analysis_id: string; value: number }[]>;
    narrative?: GroundedAnswer;
    limitations?: string[];
    warnings?: string[];
    order_basis?: string;
    comparability?: { level: "comparable" | "limited" | "not comparable"; notes: string[] };
    report?: { title: string; body: string }[];
    per_study?: { analysis_id: string; title: string; findings: string[] }[];
  };
  created_at: string;
}

export interface TreatmentBrief {
  id: string;
  analysis_id: string | null;
  condition: string;
  detail: Detail;
  status: "queued" | "running" | "completed" | "failed";
  error: string;
  content: {
    no_abnormality?: boolean;
    message?: string;
    note?: string;
    findings?: { id: string; label: string; state?: ReviewState; confirmed?: boolean; urgency?: Finding["urgency"] }[];
    inconclusive?: boolean;
    patient_context?: string;
    condition?: string;
    safety_notice?: string;
    urgent_findings?: string[];
    sections?: { title: string; body: string }[];
    medication_labels?: EvidenceItem[];
    evidence?: EvidenceItem[];
    verification?: Verification;
    sufficiency?: string;
    maturity?: Record<string, number>;
    warnings?: string[];
    model?: string;
    review_status?: string;
  };
  reviewed_by: string | null;
  reviewed_at: string | null;
  review_note: string;
  created_at: string;
}

export interface ModelCard {
  id: string;
  name: string;
  version: string;
  task: string;
  modalities: string[];
  outputs: string;
  training_data: string;
  license: string;
  source: string;
  citation: string;
  published_performance: string;
  intended_use: string;
  limitations: string[];
  evaluation_file: string | null;
  independent_evaluation: Record<string, unknown> | null;
}

export interface ModalitySupport {
  code: string;
  name: string;
  models: string[];
  supported: boolean;
}

/** A localised abnormality with its clinical name, for labelled overlays (GET /analyses/{id}/regions). */
export interface Region {
  key: string;
  finding_id: string;
  label: string;
  region: string;
  series_id: string;
  localization_id: string;
  mask_value?: number | null;
  box?: number[] | null;
  slices?: number[] | null;
  location: string;
  status: string;
}
