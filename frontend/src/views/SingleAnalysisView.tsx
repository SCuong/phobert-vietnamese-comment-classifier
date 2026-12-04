import React, { useState } from "react";
import { predictSingle } from "../api/client";
import { PredictResponse, TargetLabel } from "../types";
import {
  Clock,
  Code,
  AlertCircle,
  Activity,
  ChevronDown,
} from "lucide-react";

export const SingleAnalysisView: React.FC = () => {
  const [text, setText] = useState<string>("");
  const [loading, setLoading] = useState<boolean>(false);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const presets = [
    {
      label: "Tích cực (Khen ngợi)",
      text: "Chiếc đèn giấy tỏa ánh sáng ấm, mình thích cách gấp chân đèn.",
    },
    {
      label: "Tiêu cực (Phàn nàn)",
      text: "Nắp hộp bút rơi ra ngay khi mình mở lần đầu.",
    },
    {
      label: "Trung tính (Hỏi đáp)",
      text: "Buổi chiếu ở phòng nào và bắt đầu lúc tám giờ phải không?",
    },
    {
      label: "Độc hại (Công kích)",
      text: "Đồ hèn, biến khỏi nhóm đi.",
    },
    {
      label: "Tiếng lóng / Viết tắt",
      text: "Màu cam đẹp ghê, ưng cái viền mn ơi.",
    },
    {
      label: "Không dấu",
      text: "Cai quai binh bi dut sau mot lan dung.",
    },
  ];

  const handleAnalyze = async () => {
    if (!text.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const data = await predictSingle(text.trim());
      setResult(data);
    } catch (err: any) {
      setError(err.message || "Đã xảy ra lỗi khi dự đoán.");
      setResult(null);
    } finally {
      setLoading(false);
    }
  };

  const getLabelInfo = (label: TargetLabel) => {
    switch (label) {
      case "positive":
        return {
          text: "Tích Cực (Positive)",
          badgeClass: "badge-sentiment-positive",
          barColor: "bg-sentiment-positive",
        };
      case "negative":
        return {
          text: "Tiêu Cực (Negative)",
          badgeClass: "badge-sentiment-negative",
          barColor: "bg-sentiment-negative",
        };
      case "neutral":
        return {
          text: "Trung Tính (Neutral)",
          badgeClass: "badge-sentiment-neutral",
          barColor: "bg-sentiment-neutral",
        };
      case "toxic":
        return {
          text: "Độc Hại (Toxic)",
          badgeClass: "badge-sentiment-toxic",
          barColor: "bg-sentiment-toxic",
        };
    }
  };

  return (
    <div className="space-y-6 animate-fade-in">
      {/* 1. Primary Input Workspace */}
      <div className="bg-white rounded-xl p-5 sm:p-6 border border-slate-200 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-1">
          <div>
            <h2 className="text-lg font-bold text-slate-900">
              Phân Tích Bình Luận
            </h2>
          </div>
          <span className="text-xs text-slate-500 font-mono self-start sm:self-auto bg-slate-100 px-2 py-0.5 rounded border border-slate-200">
            {text.length} / 2,000 ký tự
          </span>
        </div>

        {/* Quick presets pills */}
        <div className="flex items-center gap-1.5 flex-wrap">
          <span className="text-xs font-medium text-slate-500 mr-1">Mẫu thử:</span>
          {presets.map((p, idx) => (
            <button
              key={idx}
              type="button"
              onClick={() => setText(p.text)}
              className="text-xs px-2.5 py-1 rounded-md bg-slate-50 text-slate-700 hover:bg-slate-100 hover:text-slate-900 transition-colors border border-slate-200 cursor-pointer"
            >
              {p.label}
            </button>
          ))}
        </div>

        {/* Text area */}
        <div className="space-y-3">
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            maxLength={2000}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
                handleAnalyze();
              }
            }}
            placeholder="Nhập nội dung bình luận tiếng Việt cần phân loại (Ví dụ: Sản phẩm rất chất lượng, giao hàng nhanh...)"
            rows={4}
            className="w-full rounded-lg border border-slate-300 p-3.5 text-sm sm:text-base focus:border-blue-600 focus:ring-2 focus:ring-blue-600/10 outline-none transition resize-y text-slate-900 placeholder:text-slate-400"
          />

          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <span className="text-xs text-slate-400">
              Nhấn <kbd className="px-1.5 py-0.5 rounded bg-slate-100 border border-slate-200 text-slate-600 font-mono text-[10px]">Ctrl + Enter</kbd> để phân tích nhanh
            </span>

            <button
              onClick={handleAnalyze}
              disabled={loading || !text.trim()}
              className="w-full sm:w-auto inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-lg bg-blue-600 text-white font-semibold text-sm hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed transition cursor-pointer shadow-xs"
            >
              {loading ? (
                <>
                  <div className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                  <span>Đang suy luận...</span>
                </>
              ) : (
                <span>Phân Tích Ngay</span>
              )}
            </button>
          </div>
        </div>
      </div>

      {/* 2. Error Message */}
      {error && (
        <div className="p-4 rounded-xl badge-status-error text-sm flex items-start gap-3">
          <AlertCircle className="w-5 h-5 text-status-error shrink-0 mt-0.5" />
          <div className="space-y-1">
            <div className="font-semibold text-xs sm:text-sm text-status-error-text">Lỗi suy luận:</div>
            <div className="text-xs leading-relaxed text-status-error-text">{error}</div>
          </div>
        </div>
      )}

      {/* 3. Prediction Result Section */}
      {result && (
        <div className="space-y-4">
          <div className="bg-white rounded-xl p-5 sm:p-6 border border-slate-200 space-y-6">
            {/* Main Result Headline */}
            <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-4 border-b border-slate-100 gap-3">
              <div>
                <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider block">
                  Kết Quả Phân Loại PhoBERT
                </span>
                <div className="flex items-center gap-3 mt-1.5">
                  <span
                    className={`px-3 py-1 rounded-lg text-sm sm:text-base font-bold border ${
                      getLabelInfo(result.predicted_label).badgeClass
                    }`}
                  >
                    {getLabelInfo(result.predicted_label).text}
                  </span>
                  <div className="flex items-baseline gap-1 text-slate-700">
                    <span className="text-xs font-medium text-slate-500">Độ tin cậy:</span>
                    <span className="text-lg font-bold font-mono text-slate-900">
                      {(result.confidence * 100).toFixed(2)}%
                    </span>
                  </div>
                </div>
              </div>

              <div className="flex items-center gap-1.5 self-start sm:self-center px-2.5 py-1 rounded-md bg-slate-100 text-slate-600 text-xs font-mono">
                <Clock className="w-3.5 h-3.5 text-slate-500" />
                <span>Độ trễ: {result.latency_ms.toFixed(1)} ms</span>
              </div>
            </div>

            {/* Probability Bars (4 Classes) */}
            <div className="space-y-2.5">
              <h3 className="text-xs font-bold text-slate-500 uppercase tracking-wider">
                Phân Phối Xác Suất (4 Nhãn Mục Tiêu)
              </h3>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                {(Object.entries(result.probabilities) as [TargetLabel, number][]).map(([label, prob]) => {
                  const info = getLabelInfo(label);
                  const isTop = label === result.predicted_label;
                  return (
                    <div
                      key={label}
                      className={`p-3 rounded-lg border transition ${
                        isTop ? "bg-slate-50 border-slate-300" : "bg-white border-slate-200"
                      }`}
                    >
                      <div className="flex justify-between items-center text-xs mb-1.5">
                        <span className={`font-semibold ${isTop ? "text-slate-900" : "text-slate-600"}`}>
                          {info.text}
                        </span>
                        <span className="font-mono font-bold text-slate-900">
                          {(prob * 100).toFixed(2)}%
                        </span>
                      </div>
                      <div className="w-full h-2 rounded-full bg-slate-100 overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all duration-300 ${info.barColor}`}
                          style={{ width: `${Math.max(prob * 100, 1)}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Progressive Disclosure for Technical Diagnostics */}
            <details className="group pt-2 border-t border-slate-100">
              <summary className="flex items-center justify-between text-xs font-semibold text-slate-600 cursor-pointer py-1.5 select-none hover:text-slate-900">
                <span className="flex items-center gap-2">
                  <Activity className="w-4 h-4 text-slate-500" />
                  <span>Chi tiết Kỹ thuật & Chẩn đoán Ngôn ngữ (PyVi & Heuristics)</span>
                </span>
                <ChevronDown className="w-4 h-4 text-slate-400 group-open:rotate-180 transition-transform" />
              </summary>

              <div className="pt-3 space-y-4">
                {/* PyVi Word Segmentation */}
                <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200 space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <div className="flex items-center gap-1.5 font-semibold text-slate-700">
                      <Code className="w-3.5 h-3.5 text-blue-600" />
                      <span>Phân Đoạn Từ Phức (PyVi Word Segmentation)</span>
                    </div>
                    <span className="text-[11px] text-slate-400 font-mono">Đưa vào PhoBERT Tokenizer</span>
                  </div>
                  <div className="p-2.5 bg-white rounded border border-slate-200 text-xs font-mono text-slate-800 break-words leading-relaxed select-all">
                    {result.segmented_text}
                  </div>
                </div>

                {/* Heuristic Signals */}
                <div className="space-y-1.5">
                  <span className="text-[11px] font-semibold text-slate-500 uppercase tracking-wider block">
                    Đặc trưng Ngữ nghĩa & Thống kê Tín hiệu
                  </span>
                  <div className="flex flex-wrap gap-2 text-xs">
                    <span className="px-2.5 py-1 rounded bg-slate-100 text-slate-700 border border-slate-200 font-medium">
                      Độ dài: <strong>{result.heuristic_signals.word_len} từ</strong>
                    </span>

                    {result.heuristic_signals.has_slang ? (
                      <span className="px-2.5 py-1 rounded badge-status-warning font-medium">
                        Phát hiện tiếng lóng / viết tắt
                      </span>
                    ) : (
                      <span className="px-2.5 py-1 rounded bg-surface-subtle text-text-muted border border-border">
                        Không chứa từ lóng
                      </span>
                    )}

                    {result.heuristic_signals.has_profanity && (
                      <span className="px-2.5 py-1 rounded badge-status-error font-medium">
                        Chứa từ ngữ thô tục / tục tĩu
                      </span>
                    )}

                    {result.heuristic_signals.has_emoji && (
                      <span className="px-2.5 py-1 rounded badge-status-info font-medium">
                        Chứa Emoji biểu cảm
                      </span>
                    )}

                    {result.heuristic_signals.has_no_diacritics && (
                      <span className="px-2.5 py-1 rounded bg-surface-subtle text-text-secondary border border-border font-medium">
                        Văn bản không dấu
                      </span>
                    )}

                    {result.heuristic_signals.is_short && (
                      <span className="px-2.5 py-1 rounded bg-slate-100 text-slate-700 border border-slate-200 font-medium">
                        Câu rất ngắn (≤ 3 từ)
                      </span>
                    )}
                  </div>
                </div>
              </div>
            </details>
          </div>
        </div>
      )}
    </div>
  );
};
