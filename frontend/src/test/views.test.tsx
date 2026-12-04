import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { OverviewView } from "../views/OverviewView";
import { BatchAnalysisView } from "../views/BatchAnalysisView";
import { MethodologyView } from "../views/MethodologyView";
import { ModelStatusBanner } from "../components/ModelStatusBanner";
import { Navbar } from "../components/Navbar";
import {
  BenchmarkResponse,
  HealthResponse,
  BatchPredictResponse,
  ModelInfoResponse,
} from "../types";
import * as apiClient from "../api/client";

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

const mockModelInfo: ModelInfoResponse = {
  model_name: "PhoBERT Social Media Classifier",
  base_model: "vinai/phobert-base-v2",
  num_classes: 4,
  target_classes: ["positive", "negative", "neutral", "toxic"],
  max_sequence_length: 256,
  model_dir: "artifacts/model/phobert_best",
  device: "cpu",
  parameters: 135000000,
};

const mockHealth: HealthResponse = {
  status: "healthy",
  model_available: true,
  device: "cpu",
  missing_files: [],
  version: "1.0.0",
};

describe("OverviewView Connectivity & Benchmark State", () => {
  it("displays clear backend-unreachable state when backend is offline without showing fake metrics", () => {
    render(
      <OverviewView
        onNavigate={() => {}}
        benchmark={null}
        benchmarkStatus="error"
        health={null}
        connectivity="backend_unreachable"
      />
    );

    // Benchmark card shows backend offline guidance
    expect(
      screen.getByText("Không thể tải số liệu benchmark: FastAPI backend chưa khởi động")
    ).toBeInTheDocument();

    // Scientific metrics must NOT be displayed
    expect(screen.queryByText("0.7806")).not.toBeInTheDocument();
    expect(screen.queryByText("0.8228")).not.toBeInTheDocument();
  });

  it("renders distinct endpoint error state when health is ready but benchmark endpoint fails", () => {
    render(
      <OverviewView
        onNavigate={() => {}}
        benchmark={null}
        benchmarkStatus="error"
        health={mockHealth}
        connectivity="ready"
      />
    );

    // Shows endpoint-specific error message
    expect(
      screen.getByText("Không thể tải số liệu benchmark từ máy chủ API (/api/benchmark)")
    ).toBeInTheDocument();
    expect(
      screen.queryByText("Không thể tải số liệu benchmark: FastAPI backend chưa khởi động")
    ).not.toBeInTheDocument();

    // Scientific metrics must NOT be displayed
    expect(screen.queryByText("0.7806")).not.toBeInTheDocument();
  });

  it("renders loading spinner state when benchmark is loading", () => {
    render(
      <OverviewView
        onNavigate={() => {}}
        benchmark={null}
        benchmarkStatus="loading"
        health={null}
        connectivity="loading"
      />
    );

    expect(screen.getByText("Đang nạp dữ liệu benchmark kiểm thử...")).toBeInTheDocument();
    expect(screen.queryByText("0.7806")).not.toBeInTheDocument();
  });

  it("renders authoritative benchmark numbers when ready and benchmark is available", () => {
    render(
      <OverviewView
        onNavigate={() => {}}
        benchmark={mockBenchmark}
        benchmarkStatus="success"
        health={mockHealth}
        connectivity="ready"
      />
    );

    expect(screen.getByText("0.7806")).toBeInTheDocument();
    expect(screen.getByText("0.8228")).toBeInTheDocument();
    expect(screen.getByText("+0.0422")).toBeInTheDocument();
    expect(screen.getByText("Kiểm định McNemar")).toBeInTheDocument();
    expect(screen.getByText("p = 0.0039")).toBeInTheDocument();
    expect(screen.getByText("χ² = 8.3165")).toBeInTheDocument();
    expect(screen.getByText("Có ý nghĩa thống kê tại α = 0.01")).toBeInTheDocument();
  });
});

describe("MethodologyView Async Resource States", () => {
  it("renders normal loading state when both resources are loading", () => {
    render(
      <MethodologyView
        benchmark={null}
        benchmarkStatus="loading"
        modelInfo={null}
        modelInfoStatus="loading"
        connectivity="loading"
      />
    );

    expect(screen.getByText("Đang nạp thông số kiến trúc mô hình...")).toBeInTheDocument();
    expect(
      screen.getByText("Đang tải kết quả benchmark chính thức từ artifacts/metrics/final_test_metrics.json...")
    ).toBeInTheDocument();
    expect(screen.queryByText("vinai/phobert-base-v2")).not.toBeInTheDocument();
    expect(screen.queryByText("78.06%")).not.toBeInTheDocument();
  });

  it("renders explicit model-info error state when /api/model-info fails while health is ready", () => {
    render(
      <MethodologyView
        benchmark={mockBenchmark}
        benchmarkStatus="success"
        modelInfo={null}
        modelInfoStatus="error"
        connectivity="ready"
      />
    );

    // Explicit error banner instead of silent fallback to hardcoded metadata
    expect(
      screen.getByText("Không thể nạp thông tin kiến trúc mô hình từ API (/api/model-info).")
    ).toBeInTheDocument();
    expect(screen.queryByText("vinai/phobert-base-v2")).not.toBeInTheDocument();
    expect(screen.queryByText("~135,000,000 Tham số")).not.toBeInTheDocument();

    // Benchmark succeeds independently
    expect(screen.getByText("78.06%")).toBeInTheDocument();
    expect(screen.getByText(/82\.28%/)).toBeInTheDocument();
  });

  it("renders explicit benchmark error state when /api/benchmark fails while health is ready", () => {
    render(
      <MethodologyView
        benchmark={null}
        benchmarkStatus="error"
        modelInfo={mockModelInfo}
        modelInfoStatus="success"
        connectivity="ready"
      />
    );

    // Section 1 model info renders successfully
    expect(screen.getByText("vinai/phobert-base-v2")).toBeInTheDocument();
    expect(screen.getByText("~135,000,000 Tham số")).toBeInTheDocument();

    // Section 5 benchmark shows explicit endpoint error
    expect(
      screen.getByText("Không thể tải số liệu benchmark từ máy chủ API (/api/benchmark)")
    ).toBeInTheDocument();
    expect(screen.queryByText("78.06%")).not.toBeInTheDocument();
  });

  it("renders full methodology data on normal success", () => {
    render(
      <MethodologyView
        benchmark={mockBenchmark}
        benchmarkStatus="success"
        modelInfo={mockModelInfo}
        modelInfoStatus="success"
        connectivity="ready"
      />
    );

    expect(screen.getByText("vinai/phobert-base-v2")).toBeInTheDocument();
    expect(screen.getByText("~135,000,000 Tham số")).toBeInTheDocument();
    expect(screen.getByText("Max Length = 256 tokens")).toBeInTheDocument();
    expect(screen.getByText("78.06%")).toBeInTheDocument();
    expect(screen.getByText(/82\.28%/)).toBeInTheDocument();
  });
});

describe("ModelStatusBanner Disentangled Connectivity", () => {
  it("renders nothing when connectivity is ready", () => {
    const { container } = render(
      <ModelStatusBanner connectivity="ready" health={mockHealth} />
    );
    expect(container.firstChild).toBeNull();
  });

  it("renders dedicated backend-offline banner when backend is unreachable", () => {
    render(
      <ModelStatusBanner connectivity="backend_unreachable" health={null} />
    );

    expect(screen.getByText("Không thể kết nối tới FastAPI Backend")).toBeInTheDocument();
    expect(screen.getByText("Backend Offline")).toBeInTheDocument();
    expect(screen.getByText(/uvicorn backend.main:app/)).toBeInTheDocument();

    // Must NOT confuse the user with checkpoint installation instructions
    expect(screen.queryByText("Yêu cầu đặt Checkpoint mô hình PhoBERT")).not.toBeInTheDocument();
  });

  it("renders checkpoint missing banner when backend is alive but weights are missing", () => {
    const missingHealth: HealthResponse = {
      status: "degraded",
      model_available: false,
      device: "cpu",
      missing_files: ["model.safetensors"],
      version: "1.0.0",
    };

    render(
      <ModelStatusBanner connectivity="checkpoint_missing" health={missingHealth} />
    );

    expect(screen.getByText("Yêu cầu đặt Checkpoint mô hình PhoBERT")).toBeInTheDocument();
    expect(screen.getByText("Chế độ Ngoại Tuyến / Offline Contract")).toBeInTheDocument();
    expect(screen.getAllByText(/model.safetensors/).length).toBeGreaterThanOrEqual(1);

    // Must NOT state backend is offline
    expect(screen.queryByText("Backend Offline")).not.toBeInTheDocument();
  });
});

describe("Navbar / Sidebar Status Removal", () => {
  it("does not render status badges in sidebar when ready, missing checkpoint, or offline", () => {
    const { unmount } = render(
      <Navbar
        currentTab="overview"
        onTabChange={() => {}}
        connectivity="ready"
        health={mockHealth}
      />
    );
    expect(screen.queryByText("Mô hình sẵn sàng")).not.toBeInTheDocument();
    unmount();

    render(
      <Navbar
        currentTab="overview"
        onTabChange={() => {}}
        connectivity="checkpoint_missing"
        health={{
          status: "degraded",
          model_available: false,
          device: "cpu",
          missing_files: ["model.safetensors"],
          version: "1.0.0",
        }}
      />
    );
    expect(screen.queryByText("Cần checkpoint")).not.toBeInTheDocument();
    expect(screen.queryByText("Backend Offline")).not.toBeInTheDocument();
  });
});

describe("BatchAnalysisView Workflow & File Contracts", () => {
  it("renders drag-and-drop zone with run button initially disabled", () => {
    render(
      <BatchAnalysisView
        batchData={null}
        onBatchUpdate={() => {}}
        onNavigate={() => {}}
      />
    );

    expect(
      screen.getByText("Kéo thả tệp CSV vào đây hoặc nhấp để chọn tệp")
    ).toBeInTheDocument();

    const runBtn = screen.getByRole("button", { name: /Bắt Đầu Phân Loại CSV/i });
    expect(runBtn).toBeDisabled();
  });

  it("rejects non-csv files immediately and keeps run button disabled", async () => {
    render(
      <BatchAnalysisView
        batchData={null}
        onBatchUpdate={() => {}}
        onNavigate={() => {}}
      />
    );

    const input = document.getElementById("csv-file-upload") as HTMLInputElement;
    const fakeTxtFile = new File(["hello world"], "notes.txt", { type: "text/plain" });

    fireEvent.change(input, { target: { files: [fakeTxtFile] } });

    await waitFor(() => {
      expect(screen.getByText("Vui lòng tải lên tệp định dạng .csv")).toBeInTheDocument();
    });

    const runBtn = screen.getByRole("button", { name: /Bắt Đầu Phân Loại CSV/i });
    expect(runBtn).toBeDisabled();
  });

  it("enables run button when inspectCsv returns valid CSV with detected column", async () => {
    vi.spyOn(apiClient, "inspectCsv").mockResolvedValueOnce({
      filename: "test.csv",
      row_count: 5,
      columns: ["id", "comment"],
      detected_text_column: "comment",
      is_valid: true,
      error_message: null,
      preview_rows: [{ id: "1", comment: "Sản phẩm tuyệt vời" }],
    });

    render(
      <BatchAnalysisView
        batchData={null}
        onBatchUpdate={() => {}}
        onNavigate={() => {}}
      />
    );

    const input = document.getElementById("csv-file-upload") as HTMLInputElement;
    const csvFile = new File(["id,comment\n1,Sản phẩm tốt"], "test.csv", { type: "text/csv" });

    fireEvent.change(input, { target: { files: [csvFile] } });

    await waitFor(() => {
      const runBtn = screen.getByRole("button", { name: /Bắt Đầu Phân Loại CSV/i });
      expect(runBtn).not.toBeDisabled();
    });
  });

  it("ignores stale inspection responses when files are rapidly reselected out of order", async () => {
    let resolveA: (res: any) => void;
    const promiseA = new Promise((resolve) => {
      resolveA = resolve;
    });

    let resolveB: (res: any) => void;
    const promiseB = new Promise((resolve) => {
      resolveB = resolve;
    });

    const inspectSpy = vi.spyOn(apiClient, "inspectCsv").mockImplementation((file: File) => {
      if (file.name === "slow_fileA.csv") return promiseA as any;
      if (file.name === "fast_fileB.csv") return promiseB as any;
      return Promise.reject(new Error("unexpected file"));
    });

    render(
      <BatchAnalysisView
        batchData={null}
        onBatchUpdate={() => {}}
        onNavigate={() => {}}
      />
    );

    const input = document.getElementById("csv-file-upload") as HTMLInputElement;
    const fileA = new File(["col_a\nvalue_a"], "slow_fileA.csv", { type: "text/csv" });
    const fileB = new File(["col_b\nvalue_b"], "fast_fileB.csv", { type: "text/csv" });

    // 1. Select file A (slow inspection started)
    fireEvent.change(input, { target: { files: [fileA] } });
    expect(inspectSpy).toHaveBeenCalledWith(fileA);

    const runBtn = screen.getByRole("button", { name: /Bắt Đầu Phân Loại CSV/i });
    expect(runBtn).toBeDisabled();

    // 2. Rapidly select file B before file A finishes
    fireEvent.change(input, { target: { files: [fileB] } });
    expect(inspectSpy).toHaveBeenCalledWith(fileB);
    expect(runBtn).toBeDisabled();

    // 3. File B resolves first (faster response)
    resolveB!({
      filename: "fast_fileB.csv",
      row_count: 10,
      columns: ["col_b", "meta_b"],
      detected_text_column: "col_b",
      is_valid: true,
      error_message: null,
      preview_rows: [{ col_b: "value_b" }],
    });

    // Verify file B inspection succeeds and run button enables
    await waitFor(() => {
      expect(runBtn).not.toBeDisabled();
    });

    const selectDropdown = screen.getByRole("combobox") as HTMLSelectElement;
    expect(selectDropdown.value).toBe("col_b");
    expect(screen.getByText(/fast_fileB\.csv/)).toBeInTheDocument();

    // 4. Stale File A resolves LAST (arriving late)
    resolveA!({
      filename: "slow_fileA.csv",
      row_count: 50,
      columns: ["col_a", "meta_a"],
      detected_text_column: "col_a",
      is_valid: true,
      error_message: null,
      preview_rows: [{ col_a: "value_a" }],
    });

    // Small delay to ensure any promise resolution handlers have executed
    await new Promise((r) => setTimeout(r, 20));

    // Run button MUST still be enabled for file B
    expect(runBtn).not.toBeDisabled();
    // Selected column MUST still be col_b (from current file B), NOT overwritten by col_a
    expect(selectDropdown.value).toBe("col_b");
    // Stale file A column must NOT be present
    expect(screen.queryByText("col_a (Gợi ý)")).not.toBeInTheDocument();
  });

  it("escapes complex comment with Vietnamese Unicode, commas, double quotes, newlines, and hash, reading generated Blob", async () => {
    const complexComment = 'Bình luận "đặc biệt", có dấu phẩy & #hashtag\nXuống dòng giữ nguyên ngữ nghĩa!';
    const mockData: BatchPredictResponse = {
      total_count: 2,
      mean_confidence: 0.98,
      total_latency_ms: 45,
      class_distribution: { positive: 2, negative: 0, neutral: 0, toxic: 0 },
      results: [
        {
          id: 1,
          text: complexComment,
          segmented_text: 'Bình_luận " đặc_biệt " , có dấu phẩy & #hashtag \n Xuống dòng giữ nguyên ngữ_nghĩa !',
          predicted_label: "positive",
          confidence: 0.9825,
          probabilities: { positive: 0.9825, negative: 0.01, neutral: 0.005, toxic: 0.0025 },
          heuristic_signals: {
            has_emoji: false,
            has_no_diacritics: false,
            has_slang: false,
            has_profanity: false,
            is_short: false,
            word_len: 12,
          },
        },
      ],
    };

    // Spreadsheet consumers should treat untrusted formula-shaped text as text.
    mockData.results.push({ ...mockData.results[0], id: 2, text: "  =1+2" });

    let capturedBlob: Blob | null = null;
    const createObjectURLSpy = vi.fn().mockImplementation((blob: Blob) => {
      capturedBlob = blob;
      return "blob:http://localhost/mock-uuid-complex";
    });
    const revokeObjectURLSpy = vi.fn();
    window.URL.createObjectURL = createObjectURLSpy;
    window.URL.revokeObjectURL = revokeObjectURLSpy;

    render(
      <BatchAnalysisView
        batchData={mockData}
        onBatchUpdate={() => {}}
        onNavigate={() => {}}
      />
    );

    const exportBtn = screen.getByRole("button", { name: /Xuất CSV Kết Quả/i });
    fireEvent.click(exportBtn);

    expect(createObjectURLSpy).toHaveBeenCalledTimes(1);
    expect(revokeObjectURLSpy).toHaveBeenCalledWith("blob:http://localhost/mock-uuid-complex");
    expect(capturedBlob).not.toBeNull();

    // 1. Verify UTF-8 BOM bytes (0xEF, 0xBB, 0xBF) are present in the Blob buffer
    const buffer = await capturedBlob!.arrayBuffer();
    const bytes = new Uint8Array(buffer);
    expect(bytes[0]).toBe(0xEF);
    expect(bytes[1]).toBe(0xBB);
    expect(bytes[2]).toBe(0xBF);

    // Also verify decode with ignoreBOM: true preserves the \uFEFF character
    const rawDecodedWithBom = new TextDecoder("utf-8", { ignoreBOM: true }).decode(buffer);
    expect(rawDecodedWithBom.startsWith("\uFEFF")).toBe(true);

    // Read the generated Blob text
    const blobText = await capturedBlob!.text();
    expect(blobText).toContain(",'  =1+2,");

    // 2. Verify Vietnamese Unicode is preserved
    expect(blobText).toContain("Bình luận");
    expect(blobText).toContain("Xuống dòng giữ nguyên ngữ nghĩa!");

    // 3. Verify '#' hashtag is present
    expect(blobText).toContain("#hashtag");

    // 4. Verify quotes are doubled
    expect(blobText).toContain('""đặc biệt""');

    // 5. Verify the field is enclosed in quotes
    expect(blobText).toContain('"Bình luận ""đặc biệt"", có dấu phẩy & #hashtag\nXuống dòng giữ nguyên ngữ nghĩa!"');

    // 6. Verify newline content is preserved inside the quoted field
    expect(blobText).toContain("\nXuống dòng");
  });

  it("downloads sample CSV file (phobert_batch_sample.csv) with UTF-8 BOM, single 'comment' header, preserved Vietnamese Unicode, and without label/category", async () => {
    let capturedBlob: Blob | null = null;
    const createObjectURLSpy = vi.fn().mockImplementation((blob: Blob) => {
      capturedBlob = blob;
      return "blob:http://localhost/mock-uuid-sample-csv";
    });
    const revokeObjectURLSpy = vi.fn();
    window.URL.createObjectURL = createObjectURLSpy;
    window.URL.revokeObjectURL = revokeObjectURLSpy;

    let downloadedFilename = "";
    const originalCreateElement = document.createElement.bind(document);
    const createElementSpy = vi.spyOn(document, "createElement").mockImplementation((tagName: string) => {
      const el = originalCreateElement(tagName);
      if (tagName === "a") {
        const originalClick = el.click.bind(el);
        el.click = vi.fn().mockImplementation(() => {
          downloadedFilename = (el as HTMLAnchorElement).download;
          originalClick();
        });
      }
      return el;
    });

    render(
      <BatchAnalysisView
        batchData={null}
        onBatchUpdate={() => {}}
        onNavigate={() => {}}
      />
    );

    // Verify helper line near upload area
    expect(
      screen.getByText(
        "CSV UTF-8/UTF-8-SIG · tối đa 5 MB · tối đa 500 dòng · chọn cột chứa nội dung sau khi tải lên"
      )
    ).toBeInTheDocument();

    // 1. Button exists
    const downloadSampleBtn = screen.getByRole("button", { name: "Tải CSV Mẫu" });
    expect(downloadSampleBtn).toBeInTheDocument();

    // Trigger download
    fireEvent.click(downloadSampleBtn);

    // 2. Downloaded filename is phobert_batch_sample.csv
    expect(createObjectURLSpy).toHaveBeenCalledTimes(1);
    expect(downloadedFilename).toBe("phobert_batch_sample.csv");
    expect(revokeObjectURLSpy).toHaveBeenCalledWith("blob:http://localhost/mock-uuid-sample-csv");
    expect(capturedBlob).not.toBeNull();

    // 3. Blob begins with UTF-8 BOM
    const buffer = await capturedBlob!.arrayBuffer();
    const bytes = new Uint8Array(buffer);
    expect(bytes[0]).toBe(0xEF);
    expect(bytes[1]).toBe(0xBB);
    expect(bytes[2]).toBe(0xBF);

    const rawDecodedWithBom = new TextDecoder("utf-8", { ignoreBOM: true }).decode(buffer);
    expect(rawDecodedWithBom.startsWith("\uFEFF")).toBe(true);

    // 4. Header is 'comment'
    const blobText = await capturedBlob!.text();
    const lines = blobText.replace(/^\uFEFF/, "").split(/\r?\n/).filter(Boolean);
    expect(lines[0]).toBe("comment");

    // 5. Vietnamese Unicode content is preserved
    expect(blobText).toContain("Cuốn sổ mở phẳng, viết ở mép trang rất dễ.");
    expect(blobText).toContain("Công tắc đèn kẹt, bật lần nào cũng phải thử lại.");
    expect(blobText).toContain("Ở tầng hai có bàn trống để làm việc không?");
    expect(blobText).toContain("Đồ vô dụng, im miệng đi.");
    expect(blobText).toContain("Chiếc đèn giấy tỏa ánh sáng ấm, mình thích cách gấp chân đèn.");

    // 6. No label or category columns exist
    expect(blobText).not.toContain("label");
    expect(blobText).not.toContain("category");

    createElementSpy.mockRestore();
  });
});
