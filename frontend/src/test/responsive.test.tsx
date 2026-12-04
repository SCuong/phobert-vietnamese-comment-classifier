import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import App from "../App";
import * as apiClient from "../api/client";
import { HealthResponse, ModelInfoResponse, BenchmarkResponse } from "../types";

const mockHealth: HealthResponse = {
  status: "healthy",
  model_available: true,
  device: "cpu",
  missing_files: [],
  version: "1.0.0",
};

const mockModelInfo: ModelInfoResponse = {
  base_model: "vinai/phobert-base-v2",
  architecture: "RobertaForSequenceClassification",
  taxonomy: ["positive", "negative", "neutral", "toxic"],
  max_sequence_length: 256,
  truncation_rate: "0.4%",
  segmenter: "pyvi",
  is_available: true,
  missing_files: [],
  checkpoint_dir: "artifacts/model/phobert_best",
};

const mockBenchmark: BenchmarkResponse = {
  test_frozen: true,
  canonical_split_fingerprint: "0dbca436b68ca937f3eee0535d766599501bb85e72b95bf0058d5fd1a75e9a10",
  test_rows: 739,
  baseline_model_name: "TF-IDF + Logistic Regression",
  baseline_macro_f1: 0.7806,
  baseline_accuracy: 0.7808,
  baseline_weighted_f1: 0.7815,
  phobert_model_name: "PhoBERT Champion (Ep 3)",
  phobert_macro_f1: 0.8228,
  phobert_accuracy: 0.8281,
  phobert_weighted_f1: 0.8281,
  delta_macro_f1: 0.0422,
  delta_accuracy: 0.0473,
  mcnemar_chi2: 8.3165,
  mcnemar_p_value: 0.00393,
  baseline_per_class: {
    positive: { precision: 0.7124, recall: 0.7757, f1_score: 0.7427, support: 214 },
    negative: { precision: 0.7903, recall: 0.7989, f1_score: 0.7946, support: 184 },
    neutral: { precision: 0.7698, recall: 0.7181, f1_score: 0.7431, support: 149 },
    toxic: { precision: 0.8674, recall: 0.8177, f1_score: 0.8418, support: 192 },
  },
  phobert_per_class: {
    positive: { precision: 0.8105, recall: 0.8443, f1_score: 0.827, support: 214 },
    negative: { precision: 0.8436, recall: 0.8207, f1_score: 0.832, support: 184 },
    neutral: { precision: 0.7483, recall: 0.7181, f1_score: 0.7329, support: 149 },
    toxic: { precision: 0.914, recall: 0.8854, f1_score: 0.8995, support: 192 },
  },
};

describe("Responsive Inspection at 390px, 768px, 1024px, and 1440px", () => {
  beforeEach(() => {
    window.history.replaceState(null, "", "/?tab=overview");
    vi.spyOn(apiClient, "getHealth").mockResolvedValue(mockHealth);
    vi.spyOn(apiClient, "getModelInfo").mockResolvedValue(mockModelInfo);
    vi.spyOn(apiClient, "getBenchmark").mockResolvedValue(mockBenchmark);
  });

  const setViewport = (width: number, height = 800) => {
    Object.defineProperty(window, "innerWidth", {
      writable: true,
      configurable: true,
      value: width,
    });
    Object.defineProperty(window, "innerHeight", {
      writable: true,
      configurable: true,
      value: height,
    });
    window.dispatchEvent(new Event("resize"));
  };

  it("inspects mobile layout at 390px (sidebar initializes collapsed, expands on click, navigates)", async () => {
    setViewport(390, 844);
    render(<App />);

    const sidebar = await screen.findByTestId("app-sidebar");
    expect(sidebar).toHaveAttribute("data-state", "collapsed");

    // Click on empty area of sidebar to expand
    fireEvent.click(sidebar);
    expect(sidebar).toHaveAttribute("data-state", "expanded");

    // Full labels visible
    expect(screen.getByText("Tổng quan")).toBeInTheDocument();
    expect(screen.getByText("Phân tích")).toBeInTheDocument();
    expect(screen.getByText("Batch")).toBeInTheDocument();
    expect(screen.getByText("Ghi chú")).toBeInTheDocument();

    // Collapse again
    const collapseBtn = screen.getByTestId("sidebar-collapse-btn");
    fireEvent.click(collapseBtn);
    expect(sidebar).toHaveAttribute("data-state", "collapsed");
  });

  it("inspects tablet layout at 768px (sidebar initializes collapsed, can expand)", async () => {
    setViewport(768, 1024);
    render(<App />);

    const sidebar = await screen.findByTestId("app-sidebar");
    expect(sidebar).toHaveAttribute("data-state", "collapsed");

    // Expand via top logo hover area
    const expandBtn = screen.getByTestId("sidebar-expand-btn");
    fireEvent.click(expandBtn);
    expect(sidebar).toHaveAttribute("data-state", "expanded");
  });

  it("inspects desktop layout at 1024px (sidebar initializes expanded)", async () => {
    setViewport(1024, 768);
    render(<App />);

    const sidebar = await screen.findByTestId("app-sidebar");
    expect(sidebar).toHaveAttribute("data-state", "expanded");
    expect(screen.getByText("Tổng quan")).toBeInTheDocument();
    expect(screen.getByText("Phân tích")).toBeInTheDocument();
  });

  it("inspects wide desktop layout at 1440px (sidebar initializes expanded, navigation works)", async () => {
    setViewport(1440, 900);
    render(<App />);

    const sidebar = await screen.findByTestId("app-sidebar");
    expect(sidebar).toHaveAttribute("data-state", "expanded");

    // Navigate to Batch
    const batchBtn = screen.getByTestId("nav-batch");
    fireEvent.click(batchBtn);

    // Verify Batch view is loaded
    expect(
      await screen.findByText("Xử Lý Tập Tin Bình Luận Hàng Loạt (Batch CSV)")
    ).toBeInTheDocument();
  });
});
