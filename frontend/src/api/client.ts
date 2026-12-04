import {
  BenchmarkResponse,
  HealthResponse,
  ModelInfoResponse,
  PredictResponse,
  BatchPredictResponse,
  CsvInspectResponse,
} from "../types";

const API_BASE = "/api";

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) {
    throw new Error(`Health check failed: HTTP ${res.status}`);
  }
  return res.json();
}

export async function fetchModelInfo(): Promise<ModelInfoResponse> {
  const res = await fetch(`${API_BASE}/model-info`);
  if (!res.ok) {
    throw new Error(`Failed to load model info: HTTP ${res.status}`);
  }
  return res.json();
}

export async function fetchBenchmark(): Promise<BenchmarkResponse> {
  const res = await fetch(`${API_BASE}/benchmark`);
  if (!res.ok) {
    throw new Error(`Failed to load benchmark metrics: HTTP ${res.status}`);
  }
  return res.json();
}

export const getHealth = fetchHealth;
export const getModelInfo = fetchModelInfo;
export const getBenchmark = fetchBenchmark;

export async function predictSingle(text: string): Promise<PredictResponse> {
  const res = await fetch(`${API_BASE}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({ detail: "Unknown server error" }));
    const msg = typeof errorData.detail === "object" ? errorData.detail.message : errorData.detail;
    throw new Error(msg || `Prediction failed: HTTP ${res.status}`);
  }

  return res.json();
}

export async function predictBatch(comments: string[]): Promise<BatchPredictResponse> {
  const res = await fetch(`${API_BASE}/predict-batch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ comments }),
  });

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({ detail: "Batch prediction failed" }));
    const msg = typeof errorData.detail === "object" ? errorData.detail.message : errorData.detail;
    throw new Error(msg || `Batch prediction failed: HTTP ${res.status}`);
  }

  return res.json();
}

export async function inspectCsv(file: File): Promise<CsvInspectResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${API_BASE}/inspect-csv`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({ detail: "Kiểm tra tệp CSV thất bại" }));
    const msg = typeof errorData.detail === "object" ? errorData.detail.message : errorData.detail;
    throw new Error(msg || `CSV inspection failed: HTTP ${res.status}`);
  }

  return res.json();
}

export async function predictCsv(file: File, textColumn?: string): Promise<BatchPredictResponse> {
  const formData = new FormData();
  formData.append("file", file);
  if (textColumn) {
    formData.append("text_column", textColumn);
  }

  const res = await fetch(`${API_BASE}/predict-csv`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({ detail: "CSV prediction failed" }));
    const msg = typeof errorData.detail === "object" ? errorData.detail.message : errorData.detail;
    throw new Error(msg || `CSV prediction failed: HTTP ${res.status}`);
  }

  return res.json();
}
