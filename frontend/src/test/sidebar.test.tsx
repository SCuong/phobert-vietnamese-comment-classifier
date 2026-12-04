import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { Sidebar } from "../components/Sidebar";
import { BatchAnalysisView } from "../views/BatchAnalysisView";
import { BatchPredictResponse, HealthResponse } from "../types";

const mockHealth: HealthResponse = {
  status: "healthy",
  model_available: true,
  device: "cpu",
  missing_files: [],
  version: "1.0.0",
};

const mockBatchData: BatchPredictResponse = {
  total_count: 5,
  mean_confidence: 0.88,
  total_latency_ms: 150,
  class_distribution: { positive: 2, negative: 1, neutral: 1, toxic: 1 },
  results: [
    {
      id: 1,
      text: "Khóa học rất hay và hữu ích!",
      segmented_text: "Khóa_học rất hay và hữu_ích !",
      predicted_label: "positive",
      confidence: 0.98,
      probabilities: { positive: 0.98, negative: 0.01, neutral: 0.005, toxic: 0.005 },
      heuristic_signals: {
        has_emoji: true,
        has_no_diacritics: false,
        has_slang: false,
        has_profanity: false,
        is_short: false,
        word_len: 7,
      },
    },
    {
      id: 2,
      text: "Dịch vụ quá tệ",
      segmented_text: "Dịch_vụ quá tệ",
      predicted_label: "negative",
      confidence: 0.85,
      probabilities: { positive: 0.05, negative: 0.85, neutral: 0.05, toxic: 0.05 },
      heuristic_signals: {
        has_emoji: false,
        has_no_diacritics: false,
        has_slang: false,
        has_profanity: false,
        is_short: true,
        word_len: 4,
      },
    },
  ],
};

describe("Sidebar Navigation & States Suite", () => {
  it("renders EXPANDED state with full app name, renamed labels, status footer, and no standalone top logo", () => {
    const onTabChange = vi.fn();
    const onToggleExpanded = vi.fn();

    render(
      <Sidebar
        currentTab="overview"
        onTabChange={onTabChange}
        connectivity="ready"
        health={mockHealth}
        benchmark={{
          test_frozen: true,
          canonical_split_fingerprint: "abc1234567890",
          test_rows: 739,
          baseline_model_name: "TF-IDF",
          baseline_macro_f1: 0.78,
          baseline_accuracy: 0.78,
          baseline_weighted_f1: 0.78,
          phobert_model_name: "PhoBERT",
          phobert_macro_f1: 0.82,
          phobert_accuracy: 0.82,
          phobert_weighted_f1: 0.82,
          delta_macro_f1: 0.04,
          delta_accuracy: 0.04,
          mcnemar_chi2: 8.3,
          mcnemar_p_value: 0.003,
          baseline_per_class: {} as any,
          phobert_per_class: {} as any,
        }}
        isExpanded={true}
        onToggleExpanded={onToggleExpanded}
      />
    );

    // Full app name shown
    expect(screen.getByText("SocialIntel")).toBeInTheDocument();
    expect(screen.getByText("PhoBERT")).toBeInTheDocument();

    // Renamed navigation labels
    expect(screen.getByText("Tổng quan")).toBeInTheDocument();
    expect(screen.getByText("Phân tích")).toBeInTheDocument();
    expect(screen.getByText("Batch")).toBeInTheDocument();
    expect(screen.getByText("Ghi chú")).toBeInTheDocument();

    // "Thống kê" removed from sidebar
    expect(screen.queryByText("Thống Kê")).not.toBeInTheDocument();
    expect(screen.queryByText("Thống kê")).not.toBeInTheDocument();

    // Status & Metadata Footer completely removed from sidebar
    expect(screen.queryByText("Mô hình sẵn sàng")).not.toBeInTheDocument();
    expect(screen.queryByText(/Split SHA:/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Test Frozen:/)).not.toBeInTheDocument();
    expect(screen.queryByText(/VinAI Research/i)).not.toBeInTheDocument();

    // Collapse toggle button present
    const collapseBtn = screen.getByTestId("sidebar-collapse-btn");
    expect(collapseBtn).toBeInTheDocument();
    fireEvent.click(collapseBtn);
    expect(onToggleExpanded).toHaveBeenCalledWith(false);
  });

  it("renders COLLAPSED state with icon-only navigation, logo hover toggle, and tooltips", () => {
    const onTabChange = vi.fn();
    const onToggleExpanded = vi.fn();

    render(
      <Sidebar
        currentTab="overview"
        onTabChange={onTabChange}
        connectivity="ready"
        health={mockHealth}
        isExpanded={false}
        onToggleExpanded={onToggleExpanded}
      />
    );

    // Sidebar has collapsed test attribute
    const aside = screen.getByTestId("app-sidebar");
    expect(aside).toHaveAttribute("data-state", "collapsed");

    // Top logo area is rendered
    const topLogoArea = screen.getByTestId("sidebar-expand-btn");
    expect(topLogoArea).toBeInTheDocument();

    // Hover top logo area triggers toggle icon transition
    fireEvent.mouseEnter(topLogoArea);
    // Clicking top logo expands the sidebar
    fireEvent.click(topLogoArea);
    expect(onToggleExpanded).toHaveBeenCalledWith(true);

    // Navigation buttons exist with tooltips for Overview, Analysis, Batch, Notes
    expect(screen.getByRole("button", { name: "Overview" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Analysis" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Batch" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Notes" })).toBeInTheDocument();

    const tooltips = screen.getAllByRole("tooltip");
    expect(tooltips.some((t) => t.textContent?.includes("Overview"))).toBe(true);
    expect(tooltips.some((t) => t.textContent?.includes("Analysis"))).toBe(true);
    expect(tooltips.some((t) => t.textContent?.includes("Batch"))).toBe(true);
    expect(tooltips.some((t) => t.textContent?.includes("Notes"))).toBe(true);
  });

  it("clicking ANY EMPTY AREA inside the collapsed sidebar expands it", () => {
    const onToggleExpanded = vi.fn();
    render(
      <Sidebar
        currentTab="overview"
        onTabChange={() => {}}
        connectivity="ready"
        health={mockHealth}
        isExpanded={false}
        onToggleExpanded={onToggleExpanded}
      />
    );

    const aside = screen.getByTestId("app-sidebar");
    // Click on sidebar background / empty area
    fireEvent.click(aside);
    expect(onToggleExpanded).toHaveBeenCalledWith(true);
  });

  it("clicking a navigation icon in collapsed sidebar navigates normally without expanding sidebar", () => {
    const onTabChange = vi.fn();
    const onToggleExpanded = vi.fn();

    render(
      <Sidebar
        currentTab="overview"
        onTabChange={onTabChange}
        connectivity="ready"
        health={mockHealth}
        isExpanded={false}
        onToggleExpanded={onToggleExpanded}
      />
    );

    const batchNavBtn = screen.getByRole("button", { name: "Batch" });
    fireEvent.click(batchNavBtn);

    // Navigates to batch
    expect(onTabChange).toHaveBeenCalledWith("batch");
    // Does NOT trigger sidebar expansion
    expect(onToggleExpanded).not.toHaveBeenCalled();
  });

  it("maintains DOM persistence without unmounting text labels and preserves stable 56px icon slots", () => {
    render(
      <Sidebar
        currentTab="overview"
        onTabChange={() => {}}
        connectivity="ready"
        health={mockHealth}
        isExpanded={false}
      />
    );

    // Verify all navigation labels remain permanently mounted in the DOM even when collapsed
    expect(screen.getByText("Tổng quan")).toBeInTheDocument();
    expect(screen.getByText("Phân tích")).toBeInTheDocument();
    expect(screen.getAllByText("Batch").length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText("Ghi chú")).toBeInTheDocument();

    // Verify sidebar has smooth symmetric transition classes and 72px collapsed width
    const aside = screen.getByTestId("app-sidebar");
    expect(aside).toHaveClass("sidebar-transition");
    expect(aside).toHaveClass("w-[72px]");

    // Verify nav buttons contain stable shrink-0 icon slots
    const navButtons = screen.getAllByRole("button");
    const iconSlots = aside.querySelectorAll(".w-\\[56px\\].shrink-0");
    expect(iconSlots.length).toBe(4);
  });
});

describe("Batch Workflow Integration Suite", () => {
  it("automatically renders results table, statistics, charts, and export in sequential flow when batch data is present", () => {
    render(
      <BatchAnalysisView
        batchData={mockBatchData}
        onBatchUpdate={() => {}}
        onNavigate={() => {}}
      />
    );

    // 1. Results table
    expect(screen.getByText("Khóa học rất hay và hữu ích!")).toBeInTheDocument();
    expect(screen.getByText("Dịch vụ quá tệ")).toBeInTheDocument();

    // 2. Statistics Section
    expect(screen.getByText("Thống Kê Tổng Hợp & Phân Phối Batch")).toBeInTheDocument();
    expect(screen.getByText("Đặc trưng ngôn ngữ & Tín hiệu Heuristic")).toBeInTheDocument();
    expect(screen.getByText("Sử dụng Biểu cảm (Emoji)")).toBeInTheDocument();

    // 3. Charts Section
    expect(screen.getByText("Biểu Đồ Phân Phối & Mức Độ Tự Tin")).toBeInTheDocument();
    expect(screen.getByText("Phân bố nhãn phân loại (Class Distribution)")).toBeInTheDocument();
    expect(screen.getByText("Phân bố mức độ tự tin (Confidence Histogram)")).toBeInTheDocument();

    // 4. Export Section
    expect(screen.getByText("Xuất Dữ Liệu Kết Quả Dự Đoán")).toBeInTheDocument();
    const exportBtn = screen.getByRole("button", { name: /Xuất CSV Kết Quả/i });
    expect(exportBtn).toBeInTheDocument();
  });
});
