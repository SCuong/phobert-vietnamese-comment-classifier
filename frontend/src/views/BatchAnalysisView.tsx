import React, { useState, useRef } from "react";
import { predictCsv, predictBatch, inspectCsv } from "../api/client";
import { BatchPredictResponse, CsvInspectResponse, TargetLabel, ViewTab } from "../types";
import {
  Upload,
  FileSpreadsheet,
  Download,
  Search,
  AlertCircle,
  FileText,
  Clock,
  Sparkles,
  CheckCircle2,
  TrendingUp,
  BarChart3,
  ArrowDown,
} from "lucide-react";
import { BatchStatisticsSection, BatchChartsSection } from "./AnalyticsView";

interface BatchAnalysisViewProps {
  batchData: BatchPredictResponse | null;
  onBatchUpdate: (data: BatchPredictResponse | null) => void;
  onNavigate: (tab: ViewTab) => void;
}

const MAX_ALLOWED_ROWS = 500;
const MAX_ALLOWED_BYTES = 5 * 1024 * 1024; // 5 MB

export const BatchAnalysisView: React.FC<BatchAnalysisViewProps> = ({
  batchData,
  onBatchUpdate,
  onNavigate: _onNavigate,
}) => {
  const [file, setFile] = useState<File | null>(null);
  const [inspectedFile, setInspectedFile] = useState<File | null>(null);
  const [inspection, setInspection] = useState<CsvInspectResponse | null>(null);
  const [columnName, setColumnName] = useState<string>("");
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(false);
  const [inspecting, setInspecting] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [searchTerm, setSearchTerm] = useState<string>("");
  const [selectedFilter, setSelectedFilter] = useState<string>("all");

  const latestRequestIdRef = useRef<number>(0);

  const processSelectedFile = async (selected: File) => {
    const requestId = ++latestRequestIdRef.current;

    // Reset any previous inspection and column selections immediately
    setFile(null);
    setInspectedFile(null);
    setInspection(null);
    setColumnName("");
    setError(null);

    if (!selected.name.toLowerCase().endsWith(".csv")) {
      setError("Vui lòng tải lên tệp định dạng .csv");
      return;
    }

    if (selected.size > MAX_ALLOWED_BYTES) {
      setError(
        `Dung lượng tệp (${(selected.size / (1024 * 1024)).toFixed(2)} MB) vượt quá giới hạn 5 MB.`
      );
      return;
    }

    setFile(selected);
    setInspecting(true);

    try {
      const inspectRes = await inspectCsv(selected);
      // Discard stale async response if another file selection was initiated
      if (requestId !== latestRequestIdRef.current) {
        return;
      }
      setInspection(inspectRes);
      setInspectedFile(selected);
      if (inspectRes.is_valid && inspectRes.columns.length > 0) {
        const detectedCol = inspectRes.detected_text_column || inspectRes.columns[0];
        setColumnName(detectedCol);
      } else {
        setColumnName("");
      }
      if (!inspectRes.is_valid && inspectRes.error_message) {
        setError(inspectRes.error_message);
      }
    } catch (err: any) {
      if (requestId !== latestRequestIdRef.current) {
        return;
      }
      setError(err.message || "Không thể phân tích cấu trúc tệp CSV.");
      setInspection(null);
      setInspectedFile(null);
      setColumnName("");
    } finally {
      if (requestId === latestRequestIdRef.current) {
        setInspecting(false);
      }
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      processSelectedFile(e.target.files[0]);
    }
  };

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(true);
  };

  const handleDragEnter = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      processSelectedFile(e.dataTransfer.files[0]);
    }
  };

  const isOversized = Boolean(inspection && inspection.row_count > MAX_ALLOWED_ROWS);
  const isMatchingFile = Boolean(
    file &&
    inspectedFile &&
    file === inspectedFile &&
    (!inspection?.filename || inspection.filename === file.name)
  );
  const canRunBatch = Boolean(
    file &&
    isMatchingFile &&
    inspection?.is_valid &&
    !isOversized &&
    columnName &&
    inspection.columns.includes(columnName) &&
    !loading &&
    !inspecting
  );

  const handleUploadAndRun = async () => {
    if (!canRunBatch || !file) return;

    setLoading(true);
    setError(null);
    try {
      const res = await predictCsv(file, columnName.trim() || undefined);
      onBatchUpdate(res);
    } catch (err: any) {
      setError(err.message || "Lỗi xử lý tệp CSV");
    } finally {
      setLoading(false);
    }
  };

  const loadSampleData = async () => {
    setLoading(true);
    setError(null);
    const demoComments = [
      "Chiếc đèn giấy tỏa ánh sáng ấm, mình thích cách gấp chân đèn.",
      "Cuốn sổ mở phẳng, viết ở mép trang rất dễ.",
      "Nắp hộp bút rơi ra ngay khi mình mở lần đầu.",
      "Công tắc đèn kẹt, bật lần nào cũng phải thử lại.",
      "Buổi chiếu ở phòng nào và bắt đầu lúc tám giờ phải không?",
      "Ở tầng hai có bàn trống để làm việc không?",
      "Đồ hèn, biến khỏi nhóm đi.",
      "Đồ vô dụng, im miệng đi.",
      "Màu cam đẹp ghê, ưng cái viền mn ơi.",
      "Cai quai binh bi dut sau mot lan dung.",
    ];

    try {
      const res = await predictBatch(demoComments);
      onBatchUpdate(res);
    } catch (err: any) {
      setError(err.message || "Lỗi nạp dữ liệu mẫu");
    } finally {
      setLoading(false);
    }
  };

  const escapeCsvCell = (val: string | number | boolean | null | undefined): string => {
    if (val === null || val === undefined) return "";
    const str = String(val);
    if (str.includes(",") || str.includes('"') || str.includes("\n") || str.includes("\r")) {
      return `"${str.replace(/"/g, '""')}"`;
    }
    return str;
  };

  const handleDownloadCsv = () => {
    if (!batchData || batchData.results.length === 0) return;

    const headers = [
      "id",
      "comment",
      "predicted_label",
      "confidence",
      "prob_positive",
      "prob_negative",
      "prob_neutral",
      "prob_toxic",
      "has_slang",
      "has_profanity",
      "has_emoji",
      "has_no_diacritics",
      "is_short",
    ];

    const rows = batchData.results.map((r) => [
      escapeCsvCell(r.id),
      escapeCsvCell(/^[\s\uFEFF]*[=+@-]|^[\t\r\n]/u.test(r.text) ? "'" + r.text : r.text),
      escapeCsvCell(r.predicted_label),
      escapeCsvCell(r.confidence.toFixed(4)),
      escapeCsvCell(r.probabilities.positive?.toFixed(4) || "0"),
      escapeCsvCell(r.probabilities.negative?.toFixed(4) || "0"),
      escapeCsvCell(r.probabilities.neutral?.toFixed(4) || "0"),
      escapeCsvCell(r.probabilities.toxic?.toFixed(4) || "0"),
      escapeCsvCell(r.heuristic_signals.has_slang ? 1 : 0),
      escapeCsvCell(r.heuristic_signals.has_profanity ? 1 : 0),
      escapeCsvCell(r.heuristic_signals.has_emoji ? 1 : 0),
      escapeCsvCell(r.heuristic_signals.has_no_diacritics ? 1 : 0),
      escapeCsvCell(r.heuristic_signals.is_short ? 1 : 0),
    ]);

    const csvContent =
      "\uFEFF" +
      [headers.map(escapeCsvCell).join(","), ...rows.map((e) => e.join(","))].join("\r\n");
    const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
    const objectUrl = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = objectUrl;
    link.download = `phobert_predictions_${Date.now()}.csv`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(objectUrl);
  };

  const scrollToSection = (id: string) => {
    const el = document.getElementById(id);
    if (el) {
      el.scrollIntoView({ behavior: "smooth" });
    }
  };

  const filteredResults =
    batchData?.results.filter((item) => {
      const matchesSearch = item.text.toLowerCase().includes(searchTerm.toLowerCase());
      const matchesFilter = selectedFilter === "all" || item.predicted_label === selectedFilter;
      return matchesSearch && matchesFilter;
    }) || [];

  const getBadgeStyle = (label: TargetLabel) => {
    switch (label) {
      case "positive":
        return "badge-sentiment-positive";
      case "negative":
        return "badge-sentiment-negative";
      case "neutral":
        return "badge-sentiment-neutral";
      case "toxic":
        return "badge-sentiment-toxic";
    }
  };

  const handleDownloadSampleCsv = () => {
    const sampleRows = [
      "Cuốn sổ mở phẳng, viết ở mép trang rất dễ.",
      "Công tắc đèn kẹt, bật lần nào cũng phải thử lại.",
      "Ở tầng hai có bàn trống để làm việc không?",
      "Đồ vô dụng, im miệng đi.",
      "Chiếc đèn giấy tỏa ánh sáng ấm, mình thích cách gấp chân đèn.",
    ];
    const csvContent =
      "\uFEFF" +
      ["comment", ...sampleRows.map((text) => `"${text.replace(/"/g, '""')}"`)].join("\r\n");
    const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
    const objectUrl = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = objectUrl;
    link.download = "phobert_batch_sample.csv";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(objectUrl);
  };

  return (
    <div className="space-y-8 animate-fade-in pb-16">
      {/* 1. Header & Step Pipeline: Upload CSV -> Inspect -> Select text column -> Run Batch */}
      <div className="bg-white rounded-xl p-5 sm:p-6 border border-slate-200 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-3 border-b border-slate-100 gap-2">
          <div>
            <h2 className="text-lg font-bold text-slate-900 flex items-center gap-2">
              <FileSpreadsheet className="w-5 h-5 text-blue-600" />
              <span>Xử Lý Tập Tin Bình Luận Hàng Loạt (Batch CSV)</span>
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Tải lên tệp CSV để phân loại tự động (giới hạn: tối đa {MAX_ALLOWED_ROWS} dòng, 5 MB).
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0 self-start sm:self-auto">
            <button
              type="button"
              onClick={handleDownloadSampleCsv}
              className="text-xs px-3 py-1.5 rounded-lg bg-slate-50 hover:bg-slate-100 text-slate-700 transition border border-slate-200 font-medium flex items-center gap-1.5 cursor-pointer shadow-2xs"
              title="Tải tệp CSV mẫu định dạng UTF-8"
              aria-label="Tải CSV Mẫu"
            >
              <Download className="w-3.5 h-3.5 text-slate-600" />
              <span>Tải CSV Mẫu</span>
            </button>
            <button
              onClick={loadSampleData}
              disabled={loading}
              className="text-xs px-3 py-1.5 rounded-lg bg-slate-50 hover:bg-slate-100 text-slate-700 transition border border-slate-200 font-medium flex items-center gap-1.5 cursor-pointer shadow-2xs"
            >
              <Sparkles className="w-3.5 h-3.5 text-blue-600" />
              <span>Nạp 10 Bình Luận Thử Nghiệm</span>
            </button>
          </div>
        </div>

        {/* 2. Drag-and-drop & Inspection Workspace */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {/* Dropzone */}
          <div
            onDragOver={handleDragOver}
            onDragEnter={handleDragEnter}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            className={`md:col-span-2 border-2 border-dashed rounded-xl p-6 flex flex-col items-center justify-center text-center cursor-pointer transition ${
              isDragging
                ? "border-blue-500 bg-blue-50/50"
                : "border-slate-300 hover:border-slate-400 bg-slate-50/50"
            }`}
          >
            <input
              type="file"
              accept=".csv"
              onChange={handleFileChange}
              className="peer sr-only"
              id="csv-file-upload"
              aria-label="Chọn tệp CSV"
            />
            <label htmlFor="csv-file-upload" className="cursor-pointer w-full flex flex-col items-center rounded-md peer-focus-visible:outline peer-focus-visible:outline-2 peer-focus-visible:outline-offset-4 peer-focus-visible:outline-brand-accent">
              <Upload className={`w-7 h-7 mb-2 ${isDragging ? "text-blue-600" : "text-slate-400"}`} />
              <span className="text-xs sm:text-sm font-semibold text-slate-700">
                {file ? file.name : "Kéo thả tệp CSV vào đây hoặc nhấp để chọn tệp"}
              </span>
              <span className="text-[11px] text-slate-400 mt-1">
                CSV UTF-8/UTF-8-SIG · tối đa 5 MB · tối đa 500 dòng · chọn cột chứa nội dung sau khi tải lên
              </span>
              {file && (
                <span className="text-xs font-mono text-blue-700 mt-1.5 bg-blue-50 px-2 py-0.5 rounded border border-blue-200">
                  {(file.size / 1024).toFixed(1)} KB
                </span>
              )}
            </label>
          </div>

          {/* Inspection and Column Selector */}
          <div className="space-y-3 flex flex-col justify-between">
            <div className="space-y-2">
              <label htmlFor="csv-comment-column" className="text-xs font-semibold text-slate-700 block">
                Cột nội dung bình luận (Target Column):
              </label>

              {inspection && inspection.columns.length > 0 ? (
                <select
                  id="csv-comment-column"
                  value={columnName}
                  onChange={(e) => setColumnName(e.target.value)}
                  className="w-full text-xs sm:text-sm px-3 py-2 rounded-lg border border-slate-300 focus:border-blue-600 outline-none bg-white font-medium text-slate-800"
                >
                  {inspection.columns.map((col) => (
                    <option key={col} value={col}>
                      {col} {col === inspection.detected_text_column ? "(Gợi ý)" : ""}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  id="csv-comment-column"
                  type="text"
                  value={columnName}
                  onChange={(e) => setColumnName(e.target.value)}
                  placeholder="Chọn tệp CSV để nạp danh sách cột"
                  disabled={!file}
                  className="w-full text-xs sm:text-sm px-3 py-2 rounded-lg border border-slate-200 bg-slate-50 text-slate-400 outline-none cursor-not-allowed"
                />
              )}

              {inspecting && (
                <p role="status" className="text-[11px] text-blue-600 animate-pulse">
                  Đang kiểm tra cấu trúc tệp CSV...
                </p>
              )}

              {inspection && (
                <div className="text-[11px] space-y-1 pt-1">
                  <div className="flex items-center justify-between text-text-secondary">
                    <span>Số dòng phát hiện:</span>
                    <span className={`font-mono font-bold ${isOversized ? "text-status-error" : "text-status-ready"}`}>
                      {inspection.row_count} / {MAX_ALLOWED_ROWS}
                    </span>
                  </div>
                  {isOversized && (
                    <p className="text-status-error font-semibold leading-tight">
                      Tệp vượt quá {MAX_ALLOWED_ROWS} dòng. Hãy chia thành các tệp nhỏ hơn.
                    </p>
                  )}
                </div>
              )}
            </div>

            <button
              onClick={handleUploadAndRun}
              disabled={!canRunBatch}
              className="w-full py-2.5 rounded-lg bg-brand-accent text-white font-semibold text-xs sm:text-sm hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed transition cursor-pointer flex items-center justify-center gap-2 shadow-xs"
            >
              {loading ? (
                <>
                  <div className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                  <span>Đang xử lý batch...</span>
                </>
              ) : (
                <>
                  <FileText className="w-4 h-4" />
                  <span>Bắt Đầu Phân Loại CSV</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* CSV Preview Drawer */}
        {inspection && inspection.preview_rows.length > 0 && (
          <div className="pt-2 border-t border-border">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-text-secondary mb-1.5">
              <CheckCircle2 className="w-3.5 h-3.5 text-status-ready" />
              <span>Xem trước 3 dòng đầu ({inspection.columns.length} cột):</span>
            </div>
            <div className="bg-surface-subtle rounded-lg p-2.5 border border-border overflow-x-auto text-[11px] font-mono space-y-1 text-text-secondary">
              {inspection.preview_rows.slice(0, 3).map((row, idx) => (
                <div key={idx} className="truncate">
                  #{idx + 1}: {JSON.stringify(row)}
                </div>
              ))}
            </div>
          </div>
        )}

        {error && (
          <div role="alert" className="p-3 rounded-lg badge-status-error text-xs flex items-center gap-2">
            <AlertCircle className="w-4 h-4 text-status-error shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </div>

      {/* 3. Results Section + 4. Statistics + 5. Charts + 6. Export */}
      {batchData && (
        <div className="space-y-8 animate-fade-in">
          {/* RESULTS TABLE SECTION */}
          <div className="space-y-4">
            {/* Summary KPI & Action Bar */}
            <div className="flex flex-col sm:flex-row sm:items-center justify-between bg-white rounded-xl p-4 sm:p-5 border border-slate-200 gap-3">
              <div className="flex flex-wrap items-center gap-4 text-xs sm:text-sm">
                <div>
                  <span className="text-slate-500">Tổng dòng:</span>{" "}
                  <strong className="text-slate-900 font-mono">{batchData.total_count}</strong>
                </div>
                <div>
                  <span className="text-slate-500">Độ tin cậy TB:</span>{" "}
                  <strong className="text-blue-700 font-mono">{(batchData.mean_confidence * 100).toFixed(1)}%</strong>
                </div>
                <div className="flex items-center gap-1 font-mono text-xs text-slate-600 bg-slate-100 px-2 py-0.5 rounded border border-slate-200">
                  <Clock className="w-3 h-3 text-slate-400" />
                  <span>{batchData.total_latency_ms.toFixed(0)} ms</span>
                </div>
              </div>

              {/* Quick jump actions */}
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => scrollToSection("batch-statistics-section")}
                  className="px-3 py-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 font-medium text-xs flex items-center gap-1.5 transition cursor-pointer border border-slate-200"
                >
                  <TrendingUp className="w-3.5 h-3.5 text-blue-600" />
                  <span>Xem Thống Kê & Biểu Đồ</span>
                  <ArrowDown className="w-3 h-3 text-slate-400" />
                </button>
              </div>
            </div>

            {/* Filters & Search */}
            <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-3 bg-white p-3 rounded-xl border border-slate-200">
              <div className="relative flex-1">
                <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={searchTerm}
                  onChange={(e) => setSearchTerm(e.target.value)}
                  placeholder="Tìm kiếm nội dung bình luận..."
                  className="w-full pl-9 pr-3 py-1.5 text-xs sm:text-sm rounded-lg border border-slate-200 focus:border-blue-600 outline-none text-slate-900"
                />
              </div>

              {/* Filter buttons */}
              <div className="flex items-center gap-1 overflow-x-auto text-xs font-medium">
                {[
                  { id: "all", label: `Tất cả (${batchData.total_count})` },
                  { id: "positive", label: `Tích cực (${batchData.class_distribution.positive || 0})` },
                  { id: "negative", label: `Tiêu cực (${batchData.class_distribution.negative || 0})` },
                  { id: "neutral", label: `Trung tính (${batchData.class_distribution.neutral || 0})` },
                  { id: "toxic", label: `Độc hại (${batchData.class_distribution.toxic || 0})` },
                ].map((btn) => (
                  <button
                    key={btn.id}
                    onClick={() => setSelectedFilter(btn.id)}
                    className={`px-2.5 py-1.5 rounded-lg shrink-0 transition cursor-pointer ${
                      selectedFilter === btn.id
                        ? "bg-slate-900 text-white font-semibold"
                        : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                    }`}
                  >
                    {btn.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Table */}
            <div className="bg-white rounded-xl border border-slate-200 overflow-hidden shadow-xs">
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs sm:text-sm border-collapse">
                  <thead className="bg-slate-50 text-slate-600 text-xs font-semibold border-b border-slate-200 uppercase tracking-wider">
                    <tr>
                      <th className="py-2.5 px-3 w-12 text-center">#</th>
                      <th className="py-2.5 px-3">Nội Dung Bình Luận</th>
                      <th className="py-2.5 px-3 w-36">Nhãn Dự Đoán</th>
                      <th className="py-2.5 px-3 w-28 text-right">Độ Tin Cậy</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 text-slate-700">
                    {filteredResults.length === 0 ? (
                      <tr>
                        <td colSpan={4} className="py-8 text-center text-slate-400 text-xs italic">
                          Không tìm thấy bình luận phù hợp với bộ lọc.
                        </td>
                      </tr>
                    ) : (
                      filteredResults.map((row) => (
                        <tr key={row.id} className="hover:bg-slate-50/70 transition">
                          <td className="py-2.5 px-3 text-center font-mono text-slate-400 text-xs">
                            {row.id}
                          </td>
                          <td className="py-2.5 px-3">
                            <p className="font-medium text-slate-900 leading-snug">{row.text}</p>
                            <p className="text-[11px] text-slate-400 font-mono mt-0.5 break-all">
                              {row.segmented_text}
                            </p>
                          </td>
                          <td className="py-2.5 px-3 whitespace-nowrap">
                            <span
                              className={`inline-block px-2 py-0.5 rounded text-xs font-bold capitalize ${getBadgeStyle(
                                row.predicted_label
                              )}`}
                            >
                              {row.predicted_label}
                            </span>
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono font-bold text-slate-900 whitespace-nowrap">
                            {(row.confidence * 100).toFixed(1)}%
                          </td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* STATISTICS SECTION */}
          <div id="batch-statistics-section" className="space-y-4 pt-4 border-t border-slate-200">
            <div className="flex items-center gap-2">
              <TrendingUp className="w-5 h-5 text-blue-600" />
              <h3 className="text-base sm:text-lg font-bold text-slate-900">
                Thống Kê Tổng Hợp & Phân Phối Batch
              </h3>
            </div>
            <BatchStatisticsSection batchData={batchData} />
          </div>

          {/* CHARTS SECTION */}
          <div id="batch-charts-section" className="space-y-4 pt-4 border-t border-slate-200">
            <div className="flex items-center gap-2">
              <BarChart3 className="w-5 h-5 text-blue-600" />
              <h3 className="text-base sm:text-lg font-bold text-slate-900">
                Biểu Đồ Phân Phối & Mức Độ Tự Tin
              </h3>
            </div>
            <BatchChartsSection batchData={batchData} />
          </div>

          {/* EXPORT SECTION */}
          <div
            id="batch-export-section"
            className="bg-white rounded-xl p-5 border border-slate-200 flex flex-col sm:flex-row items-center justify-between gap-4 shadow-xs"
          >
            <div className="space-y-1 text-center sm:text-left">
              <div className="flex items-center justify-center sm:justify-start gap-2">
                <Download className="w-4 h-4 text-emerald-600" />
                <h4 className="font-bold text-slate-900 text-sm">Xuất Dữ Liệu Kết Quả Dự Đoán</h4>
              </div>
              <p className="text-xs text-slate-500 max-w-xl">
                Tải xuống toàn bộ {batchData.total_count} dòng kết quả dự đoán nhãn phân loại, độ tự tin Softmax và các chỉ số chẩn đoán đặc trưng ngôn ngữ (định dạng CSV UTF-8 với ký tự BOM).
              </p>
            </div>
            <button
              onClick={handleDownloadCsv}
              className="px-4 py-2.5 rounded-lg bg-status-ready text-white font-semibold text-xs sm:text-sm flex items-center gap-2 hover:opacity-95 transition cursor-pointer shadow-xs shrink-0"
            >
              <Download className="w-4 h-4" />
              <span>Xuất CSV Kết Quả</span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
};

export default BatchAnalysisView;
