export type TargetLabel = "positive" | "negative" | "neutral" | "toxic";

export interface HeuristicSignals {
  has_emoji: boolean;
  has_no_diacritics: boolean;
  has_slang: boolean;
  has_profanity: boolean;
  is_short: boolean;
  word_len: number;
  char_len?: number;
  emoji_count?: number;
  has_url?: boolean;
  is_all_caps?: boolean;
  has_diacritics?: boolean;
  slang_count?: number;
  profanity_count?: number;
  matched_slang?: string[];
  matched_profanity?: string[];
}

export interface HealthResponse {
  status: "healthy" | "degraded";
  model_available: boolean;
  device: string;
  missing_files: string[];
  version: string;
}

export interface ModelInfoResponse {
  base_model: string;
  architecture: string;
  taxonomy: TargetLabel[];
  max_sequence_length: number;
  truncation_rate: string;
  segmenter: string;
  is_available: boolean;
  missing_files: string[];
  checkpoint_dir: string;
}

export interface PerClassMetrics {
  precision: number;
  recall: number;
  f1_score: number;
  support: number;
}

export interface BenchmarkResponse {
  test_frozen: boolean;
  canonical_split_fingerprint: string;
  test_rows: number;
  baseline_model_name: string;
  baseline_macro_f1: number;
  baseline_accuracy: number;
  baseline_weighted_f1: number;
  phobert_model_name: string;
  phobert_macro_f1: number;
  phobert_accuracy: number;
  phobert_weighted_f1: number;
  delta_macro_f1: number;
  delta_accuracy: number;
  mcnemar_chi2: number;
  mcnemar_p_value: number;
  baseline_per_class: Record<TargetLabel, PerClassMetrics>;
  phobert_per_class: Record<TargetLabel, PerClassMetrics>;
}

export interface PredictResponse {
  predicted_label: TargetLabel;
  confidence: number;
  probabilities: Record<TargetLabel, number>;
  segmented_text: string;
  heuristic_signals: HeuristicSignals;
  latency_ms: number;
}

export interface BatchItemResult {
  id: number;
  text: string;
  segmented_text: string;
  predicted_label: TargetLabel;
  confidence: number;
  probabilities: Record<TargetLabel, number>;
  heuristic_signals: HeuristicSignals;
}

export interface BatchPredictResponse {
  results: BatchItemResult[];
  total_count: number;
  class_distribution: Record<TargetLabel, number>;
  mean_confidence: number;
  total_latency_ms: number;
}

export interface CsvInspectResponse {
  filename?: string | null;
  columns: string[];
  detected_text_column: string;
  row_count: number;
  max_rows_allowed: number;
  is_valid: boolean;
  preview_rows: Record<string, string>[];
  error_message?: string | null;
}

export type ViewTab = "overview" | "single" | "batch" | "analytics" | "methodology";

export type SystemConnectivity = "loading" | "backend_unreachable" | "checkpoint_missing" | "ready";

export type AsyncResourceStatus = "loading" | "success" | "error";
