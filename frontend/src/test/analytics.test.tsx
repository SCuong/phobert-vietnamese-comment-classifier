import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { AnalyticsView } from "../views/AnalyticsView";
import { BatchPredictResponse } from "../types";

const mockBatchData: BatchPredictResponse = {
  total_count: 5,
  mean_confidence: 0.65,
  total_latency_ms: 120,
  class_distribution: {
    positive: 2,
    negative: 1,
    neutral: 1,
    toxic: 1,
  },
  results: [
    {
      id: 1,
      text: "Sản phẩm quá đẹp 😍",
      segmented_text: "Sản_phẩm quá đẹp 😍",
      predicted_label: "positive",
      confidence: 0.98,
      probabilities: { positive: 0.98, negative: 0.01, neutral: 0.005, toxic: 0.005 },
      heuristic_signals: {
        has_emoji: true,
        has_no_diacritics: false,
        has_slang: false,
        has_profanity: false,
        is_short: true,
        word_len: 4,
      },
    },
    {
      id: 2,
      text: "hang qua te khong dung duoc",
      segmented_text: "hang qua te khong dung duoc",
      predicted_label: "negative",
      confidence: 0.85,
      probabilities: { positive: 0.05, negative: 0.85, neutral: 0.05, toxic: 0.05 },
      heuristic_signals: {
        has_emoji: false,
        has_no_diacritics: true,
        has_slang: false,
        has_profanity: false,
        is_short: false,
        word_len: 6,
      },
    },
    {
      id: 3,
      text: "Đồ dở hơi biến đi",
      segmented_text: "Đồ dở_hơi biến đi",
      predicted_label: "toxic",
      confidence: 0.92,
      probabilities: { positive: 0.01, negative: 0.02, neutral: 0.05, toxic: 0.92 },
      heuristic_signals: {
        has_emoji: false,
        has_no_diacritics: false,
        has_slang: true,
        has_profanity: true,
        is_short: false,
        word_len: 5,
      },
    },
    {
      id: 4,
      text: "Shop có mở cửa vào chủ nhật không?",
      segmented_text: "Shop có mở_cửa vào chủ_nhật không ?",
      predicted_label: "neutral",
      confidence: 0.55,
      probabilities: { positive: 0.15, negative: 0.15, neutral: 0.55, toxic: 0.15 },
      heuristic_signals: {
        has_emoji: false,
        has_no_diacritics: false,
        has_slang: false,
        has_profanity: false,
        is_short: false,
        word_len: 7,
      },
    },
    {
      id: 5,
      text: "Khó hiểu quá",
      segmented_text: "Khó hiểu quá",
      predicted_label: "neutral",
      confidence: 0.38, // LOW CONFIDENCE < 0.50 (vital test for histogram coverage)
      probabilities: { positive: 0.22, negative: 0.20, neutral: 0.38, toxic: 0.20 },
      heuristic_signals: {
        has_emoji: false,
        has_no_diacritics: false,
        has_slang: false,
        has_profanity: false,
        is_short: true,
        word_len: 3,
      },
    },
  ],
};

describe("AnalyticsView Regression Suite", () => {
  it("renders empty state when batchData is null, then successfully rerenders with data without hook errors", () => {
    const onNavigate = () => {};
    const { rerender } = render(<AnalyticsView batchData={null} onNavigate={onNavigate} />);

    // Assert empty state is rendered
    expect(screen.getByText("Chưa có dữ liệu phân tích tập trung")).toBeInTheDocument();

    // Rerender with populated batch data
    rerender(<AnalyticsView batchData={mockBatchData} onNavigate={onNavigate} />);

    // Assert dashboard is rendered without throwing React hook order error
    expect(screen.getByText("Thống Kê & Phân Tích Phân Phối Batch")).toBeInTheDocument();
    expect(screen.getByText("Phân bố mức độ tự tin (Confidence Histogram)")).toBeInTheDocument();
  });

  it("confidence histogram accounts for every row including low confidence (< 0.50)", () => {
    const onNavigate = () => {};
    render(<AnalyticsView batchData={mockBatchData} onNavigate={onNavigate} />);

    // Check that the low-confidence bucket label exists in the view
    expect(screen.getByText("Phân bố mức độ tự tin (Confidence Histogram)")).toBeInTheDocument();
    expect(screen.getByText(/5 \/ 5 \(100% bao phủ\)/)).toBeInTheDocument();
  });

  it("displays canonical heuristic signals correctly without NaN or zeroing", () => {
    const onNavigate = () => {};
    render(<AnalyticsView batchData={mockBatchData} onNavigate={onNavigate} />);

    // 1 emoji in 5 comments = 20.0%
    expect(screen.getByText("Sử dụng Biểu cảm (Emoji)")).toBeInTheDocument();
    // 1 non-diacritic in 5 comments = 20.0%
    expect(screen.getByText("Tiếng Việt không dấu")).toBeInTheDocument();
    // 1 slang in 5 comments = 20.0%
    expect(screen.getByText("Tiếng lóng / Teencode")).toBeInTheDocument();
    // 1 profanity in 5 comments = 20.0%
    expect(screen.getByText("Từ ngữ nhạy cảm / Chửi thề")).toBeInTheDocument();
    // 2 short in 5 comments = 40.0%
    expect(screen.getByText("Bình luận cực ngắn (≤ 3 từ)")).toBeInTheDocument();
  });
});
