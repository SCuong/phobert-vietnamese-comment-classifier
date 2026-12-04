import React from "react";
import { ViewTab, BenchmarkResponse, HealthResponse, SystemConnectivity, AsyncResourceStatus } from "../types";
import {
  ArrowRight,
  FileSpreadsheet,
  AlertCircle,
  MessageSquare,
} from "lucide-react";

interface OverviewViewProps {
  onNavigate: (tab: ViewTab) => void;
  benchmark: BenchmarkResponse | null;
  benchmarkStatus: AsyncResourceStatus;
  health: HealthResponse | null;
  connectivity: SystemConnectivity;
}

export const OverviewView: React.FC<OverviewViewProps> = ({
  onNavigate,
  benchmark,
  benchmarkStatus,
  health: _health,
  connectivity,
}) => {
  const classes = [
    {
      id: "positive",
      label: "Tích cực (Positive)",
      badge: "badge-sentiment-positive",
      desc: "Khen ngợi, cảm ơn, hài lòng về dịch vụ, sản phẩm hoặc nội dung.",
      example: "Video chia sẻ rất bổ ích và dễ hiểu, cảm ơn bạn nhiều!",
    },
    {
      id: "negative",
      label: "Tiêu cực (Negative)",
      badge: "badge-sentiment-negative",
      desc: "Bất mãn, chê bai, thất vọng, phản hồi chất lượng kém không lăng mạ.",
      example: "Chất lượng sản phẩm quá tệ, dùng một lần là hỏng luôn.",
    },
    {
      id: "neutral",
      label: "Trung tính (Neutral)",
      badge: "badge-sentiment-neutral",
      desc: "Câu hỏi thông tin, trung lập, không chứa cảm xúc tiêu cực hay thù địch.",
      example: "Shop cho mình hỏi địa chỉ chi nhánh tại Hà Nội ở đâu ạ?",
    },
    {
      id: "toxic",
      label: "Độc hại (Toxic)",
      badge: "badge-sentiment-toxic",
      desc: "Chửi bới thô tục, công kích cá nhân, xúc phạm danh dự hoặc quấy rối.",
      example: "Con này ngu vãi l**, biến mẹ mày đi cho sạch mạng.",
    },
  ];

  return (
    <div className="space-y-6 sm:space-y-8 animate-fade-in">
      {/* 1. Concise Purpose Hero */}
      <section className="bg-surface rounded-xl p-4 sm:p-8 border border-border shadow-xs">
        <div className="max-w-3xl space-y-4">
          <div className="space-y-2">
            <h1 className="text-lg sm:text-3xl font-bold text-text-primary tracking-tight leading-snug">
              Phân Loại Bình Luận Mạng Xã Hội Tiếng Việt
            </h1>
            <p className="text-xs sm:text-base text-text-secondary leading-relaxed">
              Hệ thống phân loại bình luận tiếng Việt 4 nhãn (Tích cực, Tiêu cực, Trung tính, Độc hại)
              kết hợp tiền xử lý phân đoạn từ PyVi.
            </p>
          </div>

          {/* Action CTAs */}
          <div className="pt-1 flex flex-col sm:flex-row items-stretch sm:items-center gap-2.5 sm:gap-3">
            <button
              onClick={() => onNavigate("single")}
              className="w-full sm:w-auto inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-brand-accent text-white text-sm font-semibold hover:bg-blue-700 transition cursor-pointer shadow-xs focus:ring-2 focus:ring-blue-500/20"
            >
              <MessageSquare className="w-4 h-4" />
              <span>Phân Tích Bình Luận Đơn</span>
              <ArrowRight className="w-4 h-4" />
            </button>
            <button
              onClick={() => onNavigate("batch")}
              className="w-full sm:w-auto inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-surface-muted text-text-primary text-sm font-medium hover:bg-slate-200 transition cursor-pointer border border-border focus:ring-2 focus:ring-blue-500/20"
            >
              <FileSpreadsheet className="w-4 h-4 text-text-secondary" />
              <span>Xử Lý Tập Tin CSV</span>
            </button>
          </div>
        </div>
      </section>

      {/* 2. Benchmark Comparison Section */}
      <section className="bg-surface rounded-xl p-4 sm:p-6 border border-border shadow-xs">
        <div className="pb-4 border-b border-border">
          <h2 className="text-base sm:text-lg font-bold text-text-primary">
            Kết Quả Benchmark
          </h2>
        </div>

        {benchmark ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 pt-5">
            {/* Baseline Card */}
            <div className="p-4 rounded-lg bg-surface-subtle border border-border flex flex-col justify-between">
              <div>
                <span className="text-xs font-semibold text-text-muted block">Baseline (TF-IDF + LR)</span>
                <div className="mt-2 flex items-baseline gap-2">
                  <span className="text-2xl font-bold text-text-primary font-mono">
                    {benchmark.baseline_macro_f1.toFixed(4)}
                  </span>
                  <span className="text-xs text-text-muted font-medium">Macro F1</span>
                </div>
              </div>
              <span className="text-xs text-text-muted block mt-1">
                Accuracy: {(benchmark.baseline_accuracy * 100).toFixed(2)}%
              </span>
            </div>

            {/* PhoBERT Card */}
            <div className="p-4 rounded-lg bg-brand-subtle border border-brand-border flex flex-col justify-between">
              <div>
                <span className="text-xs font-semibold text-brand block">PhoBERT Champion (Ep 3)</span>
                <div className="mt-2 flex items-baseline gap-2">
                  <span className="text-2xl font-bold text-brand font-mono">
                    {benchmark.phobert_macro_f1.toFixed(4)}
                  </span>
                  <span className="text-xs text-brand-accent font-medium">Macro F1</span>
                </div>
              </div>
              <span className="text-xs text-brand-accent block mt-1">
                Accuracy: {(benchmark.phobert_accuracy * 100).toFixed(2)}%
              </span>
            </div>

            {/* Improvement Card */}
            <div className="p-4 rounded-lg bg-status-ready-subtle border border-status-ready-border flex flex-col justify-between">
              <div>
                <span className="text-xs font-semibold text-status-ready-text block">Tăng Trưởng Tuyệt Đối (Δ)</span>
                <div className="mt-2 flex items-baseline gap-2">
                  <span className="text-2xl font-bold text-status-ready font-mono">
                    +{benchmark.delta_macro_f1.toFixed(4)}
                  </span>
                  <span className="text-xs text-status-ready-text font-medium">F1 Score</span>
                </div>
              </div>
              <span className="text-xs text-status-ready-text block mt-1">
                Δ Accuracy: +{(benchmark.delta_accuracy * 100).toFixed(2)}%
              </span>
            </div>

            {/* McNemar Card */}
            <div className="p-4 rounded-lg bg-surface-subtle border border-border flex flex-col justify-between">
              <div>
                <span className="text-xs font-semibold text-text-muted block">Kiểm định McNemar</span>
                <div className="mt-2 flex items-baseline gap-2">
                  <span className="text-2xl font-bold text-text-primary font-mono">
                    p = {benchmark.mcnemar_p_value.toFixed(4)}
                  </span>
                </div>
                <span className="text-xs text-text-muted font-mono block mt-1">
                  χ² = {benchmark.mcnemar_chi2.toFixed(4)}
                </span>
              </div>
              <span className="text-xs text-status-ready font-medium block mt-2">
                Có ý nghĩa thống kê tại α = 0.01
              </span>
            </div>
          </div>
        ) : benchmarkStatus === "loading" ? (
          <div className="py-8 text-center text-text-muted text-sm">
            <div className="w-5 h-5 mx-auto mb-2 border-2 border-brand-accent border-t-transparent rounded-full animate-spin" />
            <p className="font-medium text-text-secondary text-xs">Đang nạp dữ liệu benchmark kiểm thử...</p>
          </div>
        ) : connectivity === "backend_unreachable" ? (
          <div className="py-8 text-center text-text-muted text-sm space-y-1">
            <AlertCircle className="w-5 h-5 mx-auto text-status-error mb-1" />
            <p className="font-semibold text-status-error-text text-xs sm:text-sm">
              Không thể tải số liệu benchmark: FastAPI backend chưa khởi động
            </p>
            <p className="text-xs text-text-muted">
              Khởi động máy chủ: <code className="font-mono bg-surface-muted px-1 py-0.5 rounded text-text-primary">python -m uvicorn backend.main:app --port 8000</code>
            </p>
          </div>
        ) : (
          <div className="py-8 text-center text-text-muted text-sm space-y-1">
            <AlertCircle className="w-5 h-5 mx-auto text-status-error mb-1" />
            <p className="font-semibold text-status-error-text text-xs sm:text-sm">
              Không thể tải số liệu benchmark từ máy chủ API (/api/benchmark)
            </p>
            <p className="text-xs text-text-muted">
              Vui lòng kiểm tra tệp artifacts/metrics/final_test_metrics.json và endpoint benchmark trên FastAPI backend.
            </p>
          </div>
        )}
      </section>

      {/* 3. 4-Class Taxonomy Compact Grid */}
      <section className="space-y-3">
        <div>
          <h3 className="text-base font-bold text-text-primary">4 Nhãn Phân Loại Mục Tiêu</h3>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {classes.map((c) => (
            <div key={c.id} className="p-4 rounded-xl bg-surface border border-border flex flex-col justify-between space-y-2">
              <div className="space-y-1.5">
                <span className={`inline-block px-2 py-0.5 rounded text-xs font-semibold ${c.badge}`}>
                  {c.label}
                </span>
                <p className="text-xs text-text-secondary leading-relaxed">
                  {c.desc}
                </p>
              </div>
              <div className="p-2 rounded bg-surface-subtle text-[11px] text-text-secondary font-mono italic border border-border">
                "{c.example}"
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};
