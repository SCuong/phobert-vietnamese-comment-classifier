import React, { useMemo } from "react";
import { BatchPredictResponse, ViewTab, TargetLabel } from "../types";
import {
  BarChart3,
  PieChart as PieChartIcon,
  TrendingUp,
  AlertTriangle,
  ArrowRight,
  ShieldCheck,
} from "lucide-react";
import {
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  CartesianGrid,
} from "recharts";

interface AnalyticsViewProps {
  batchData: BatchPredictResponse | null;
  onNavigate: (tab: ViewTab) => void;
}

export const CLASS_COLORS: Record<TargetLabel, string> = {
  positive: "#059669", // sentiment.positive
  negative: "#e11d48", // sentiment.negative
  neutral: "#475569",  // sentiment.neutral
  toxic: "#d97706",    // sentiment.toxic
};

export const CLASS_LABELS: Record<TargetLabel, string> = {
  positive: "Tích cực",
  negative: "Tiêu cực",
  neutral: "Trung tính",
  toxic: "Độc hại",
};

export const EmptyAnalyticsView: React.FC<{ onNavigate: (tab: ViewTab) => void }> = ({ onNavigate }) => (
  <div className="max-w-2xl mx-auto py-16 px-4 text-center space-y-4 animate-fade-in">
    <div className="w-14 h-14 bg-slate-100 border border-slate-200 text-slate-700 rounded-xl flex items-center justify-center mx-auto shadow-xs">
      <BarChart3 className="w-7 h-7 text-blue-600" />
    </div>
    <div className="space-y-1.5">
      <h2 className="text-xl font-bold text-slate-900">
        Chưa có dữ liệu phân tích tập trung
      </h2>
      <p className="text-slate-500 max-w-md mx-auto text-xs sm:text-sm leading-relaxed">
        Biểu đồ và phân tích phân phối chỉ khả dụng khi bạn tải lên tệp CSV
        hoặc chạy thử nghiệm dữ liệu hàng loạt trong mục Batch.
      </p>
    </div>
    <div className="pt-2">
      <button
        onClick={() => onNavigate("batch")}
        className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-blue-600 hover:bg-blue-700 text-white font-semibold text-xs sm:text-sm transition cursor-pointer shadow-xs"
      >
        <span>Đi đến Batch</span>
        <ArrowRight className="w-4 h-4" />
      </button>
    </div>
  </div>
);

export const BatchStatisticsSection: React.FC<{ batchData: BatchPredictResponse }> = ({ batchData }) => {
  const { results, total_count, mean_confidence, total_latency_ms } = batchData;

  const toxicCount = useMemo(() => {
    return results.filter((r) => r.predicted_label === "toxic").length;
  }, [results]);

  const toxicRate = total_count > 0 ? ((toxicCount / total_count) * 100).toFixed(1) : "0.0";

  // Heuristic diagnostic aggregate rates using canonical Python keys
  const heuristicStats = useMemo(() => {
    let slangCount = 0;
    let profanityCount = 0;
    let emojiCount = 0;
    let nonDiacriticCount = 0;
    let shortCount = 0;

    results.forEach((item) => {
      const h = item.heuristic_signals;
      if (h.has_slang) slangCount++;
      if (h.has_profanity) profanityCount++;
      if (h.has_emoji) emojiCount++;
      if (h.has_no_diacritics) nonDiacriticCount++;
      if (h.is_short) shortCount++;
    });

    return [
      {
        label: "Tiếng lóng / Teencode",
        count: slangCount,
        rate: total_count > 0 ? ((slangCount / total_count) * 100).toFixed(1) : "0.0",
        color: "bg-status-warning",
      },
      {
        label: "Từ ngữ nhạy cảm / Chửi thề",
        count: profanityCount,
        rate: total_count > 0 ? ((profanityCount / total_count) * 100).toFixed(1) : "0.0",
        color: "bg-status-error",
      },
      {
        label: "Sử dụng Biểu cảm (Emoji)",
        count: emojiCount,
        rate: total_count > 0 ? ((emojiCount / total_count) * 100).toFixed(1) : "0.0",
        color: "bg-blue-600",
      },
      {
        label: "Tiếng Việt không dấu",
        count: nonDiacriticCount,
        rate: total_count > 0 ? ((nonDiacriticCount / total_count) * 100).toFixed(1) : "0.0",
        color: "bg-purple-600",
      },
      {
        label: "Bình luận cực ngắn (≤ 3 từ)",
        count: shortCount,
        rate: total_count > 0 ? ((shortCount / total_count) * 100).toFixed(1) : "0.0",
        color: "bg-slate-500",
      },
    ];
  }, [results, total_count]);

  const sortedByConfidence = useMemo(() => {
    return [...results].sort((a, b) => a.confidence - b.confidence);
  }, [results]);

  const lowestConfidence = sortedByConfidence.slice(0, 4);
  const highestConfidence = [...sortedByConfidence].reverse().slice(0, 4);

  return (
    <div className="space-y-6">
      {/* Summary KPI Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 sm:gap-4">
        <div className="p-4 rounded-xl bg-white border border-slate-200">
          <p className="text-xs font-semibold text-slate-500 uppercase tracking-wider">
            Tổng số bình luận
          </p>
          <p className="text-2xl font-bold text-slate-900 mt-1 font-mono">
            {total_count.toLocaleString()}
          </p>
          <span className="text-[11px] text-slate-400">Đã gắn nhãn tự động</span>
        </div>

        <div className="p-4 rounded-xl bg-white border border-slate-200">
          <p className="text-xs font-semibold text-slate-500 uppercase tracking-wider">
            Độ tự tin trung bình
          </p>
          <p className="text-2xl font-bold text-slate-900 mt-1 font-mono">
            {(mean_confidence * 100).toFixed(1)}%
          </p>
          <span className="text-[11px] text-status-ready font-medium">PhoBERT Softmax score</span>
        </div>

        <div className="p-4 rounded-xl bg-white border border-slate-200">
          <p className="text-xs font-semibold text-slate-500 uppercase tracking-wider">
            Tổng thời gian xử lý
          </p>
          <p className="text-2xl font-bold text-slate-900 mt-1 font-mono">
            {total_latency_ms.toFixed(0)} ms
          </p>
          <span className="text-[11px] text-slate-400">
            ~{(total_latency_ms / (total_count || 1)).toFixed(1)} ms/mẫu
          </span>
        </div>

        <div className="p-4 rounded-xl bg-white border border-slate-200">
          <p className="text-xs font-semibold text-slate-500 uppercase tracking-wider">
            Tỉ lệ Độc hại (Toxic)
          </p>
          <p className="text-2xl font-bold text-slate-900 mt-1 font-mono">
            {toxicRate}%
          </p>
          <span className="text-[11px] text-status-warning font-medium">
            {toxicCount} bình luận cần kiểm duyệt
          </span>
        </div>
      </div>

      {/* Heuristic Diagnostic Rates */}
      <div className="p-5 sm:p-6 rounded-xl bg-white border border-slate-200 space-y-4">
        <div>
          <h3 className="font-semibold text-slate-900 text-sm sm:text-base">
            Đặc trưng ngôn ngữ & Tín hiệu Heuristic
          </h3>
          <p className="text-xs text-slate-500">
            Thống kê các đặc tính ngôn ngữ mạng xã hội Việt Nam phát hiện trong tập dữ liệu
          </p>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
          {heuristicStats.map((item, idx) => (
            <div key={idx} className="p-3.5 rounded-lg border border-slate-200 bg-slate-50/60 space-y-1.5">
              <div className="flex items-center justify-between text-xs font-semibold text-slate-700">
                <span>{item.label}</span>
                <span className="text-slate-900 font-bold font-mono">{item.rate}%</span>
              </div>
              <div className="w-full bg-slate-200 h-1.5 rounded-full overflow-hidden">
                <div
                  className={`h-full ${item.color} rounded-full transition-all duration-300`}
                  style={{ width: `${item.rate}%` }}
                />
              </div>
              <p className="text-[11px] text-slate-400">
                {item.count} trên tổng số {total_count} bình luận
              </p>
            </div>
          ))}
        </div>
      </div>

      {/* Extreme Samples (Lowest vs Highest Confidence) */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Lowest Confidence - Needs Review */}
        <div className="p-5 sm:p-6 rounded-xl bg-white border border-slate-200 space-y-3">
          <div className="flex items-center gap-2 text-status-warning-text">
            <AlertTriangle className="w-4 h-4 text-status-warning shrink-0" />
            <h3 className="font-semibold text-sm sm:text-base">
              Bình luận có độ tự tin thấp nhất (Cần kiểm duyệt thủ công)
            </h3>
          </div>

          <div className="space-y-2.5">
            {lowestConfidence.map((item) => (
              <div
                key={item.id}
                className="p-3 rounded-lg border border-slate-200 bg-slate-50 space-y-1.5"
              >
                <div className="flex items-center justify-between">
                  <span
                    className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-semibold text-white uppercase"
                    style={{ backgroundColor: CLASS_COLORS[item.predicted_label] }}
                  >
                    {CLASS_LABELS[item.predicted_label]}
                  </span>
                  <span className="text-xs font-mono font-bold text-status-warning">
                    Độ tự tin: {(item.confidence * 100).toFixed(1)}%
                  </span>
                </div>
                <p className="text-xs text-slate-800 line-clamp-2">
                  "{item.text}"
                </p>
              </div>
            ))}
          </div>
        </div>

        {/* Highest Confidence - Clear Decisions */}
        <div className="p-5 sm:p-6 rounded-xl bg-white border border-slate-200 space-y-3">
          <div className="flex items-center gap-2 text-status-ready-text">
            <ShieldCheck className="w-4 h-4 text-status-ready shrink-0" />
            <h3 className="font-semibold text-sm sm:text-base">
              Bình luận có độ tự tin cao nhất (Quyết định rõ ràng)
            </h3>
          </div>

          <div className="space-y-2.5">
            {highestConfidence.map((item) => (
              <div
                key={item.id}
                className="p-3 rounded-lg border border-slate-200 bg-slate-50 space-y-1.5"
              >
                <div className="flex items-center justify-between">
                  <span
                    className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-semibold text-white uppercase"
                    style={{ backgroundColor: CLASS_COLORS[item.predicted_label] }}
                  >
                    {CLASS_LABELS[item.predicted_label]}
                  </span>
                  <span className="text-xs font-mono font-bold text-status-ready">
                    Độ tự tin: {(item.confidence * 100).toFixed(1)}%
                  </span>
                </div>
                <p className="text-xs text-slate-800 line-clamp-2">
                  "{item.text}"
                </p>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};

export const BatchChartsSection: React.FC<{ batchData: BatchPredictResponse }> = ({ batchData }) => {
  const { results, total_count } = batchData;

  // Distribution chart data
  const pieData = useMemo(() => {
    const counts: Record<TargetLabel, number> = {
      positive: 0,
      negative: 0,
      neutral: 0,
      toxic: 0,
    };
    results.forEach((item) => {
      if (counts[item.predicted_label] !== undefined) {
        counts[item.predicted_label]++;
      }
    });

    return (Object.keys(counts) as TargetLabel[]).map((label) => ({
      name: CLASS_LABELS[label],
      labelKey: label,
      value: counts[label],
      percentage: total_count > 0 ? ((counts[label] / total_count) * 100).toFixed(1) : "0",
      color: CLASS_COLORS[label],
    }));
  }, [results, total_count]);

  // Complete Confidence histogram buckets (0.0 to 1.0)
  const confidenceHistogram = useMemo(() => {
    const buckets = [
      { range: "< 50%", min: 0.0, max: 0.5, count: 0 },
      { range: "50-60%", min: 0.5, max: 0.6, count: 0 },
      { range: "60-70%", min: 0.6, max: 0.7, count: 0 },
      { range: "70-80%", min: 0.7, max: 0.8, count: 0 },
      { range: "80-90%", min: 0.8, max: 0.9, count: 0 },
      { range: "90-100%", min: 0.9, max: 1.01, count: 0 },
    ];

    results.forEach((item) => {
      const conf = item.confidence;
      for (const b of buckets) {
        if (conf >= b.min && conf < b.max) {
          b.count++;
          break;
        }
      }
    });

    return buckets;
  }, [results]);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
      {/* Class Distribution Donut */}
      <div className="p-5 sm:p-6 rounded-xl bg-white border border-slate-200 flex flex-col justify-between">
        <div className="flex items-center justify-between mb-3">
          <div>
            <h3 className="font-semibold text-slate-900 text-sm sm:text-base">
              Phân bố nhãn phân loại (Class Distribution)
            </h3>
          </div>
          <PieChartIcon className="w-4 h-4 text-slate-400" />
        </div>

        <div className="h-60 w-full min-w-0">
          <ResponsiveContainer width="100%" height="100%">
            <PieChart>
              <Pie
                data={pieData}
                cx="50%"
                cy="50%"
                innerRadius={55}
                outerRadius={85}
                paddingAngle={2}
                dataKey="value"
              >
                {pieData.map((entry) => (
                  <Cell key={entry.labelKey} fill={entry.color} />
                ))}
              </Pie>
              <Tooltip
                formatter={(val: any, name: any, item: any) => [
                  `${val} mẫu (${item.payload.percentage}%)`,
                  name,
                ]}
                contentStyle={{
                  borderRadius: "0.5rem",
                  border: "1px solid #e2e8f0",
                  fontSize: "0.75rem",
                }}
              />
              <Legend
                verticalAlign="bottom"
                height={32}
                iconType="circle"
                formatter={(val, entry: any) => (
                  <span className="text-xs text-slate-700 font-medium mr-2">
                    {val} ({entry.payload.percentage}%)
                  </span>
                )}
              />
            </PieChart>
          </ResponsiveContainer>
        </div>

        <div className="mt-3 pt-3 border-t border-slate-100 grid grid-cols-2 gap-2 text-xs">
          {pieData.map((d) => (
            <div
              key={d.labelKey}
              className="flex items-center justify-between p-2 rounded-lg bg-slate-50 border border-slate-100"
            >
              <div className="flex items-center gap-2">
                <span
                  className="w-2.5 h-2.5 rounded-full"
                  style={{ backgroundColor: d.color }}
                />
                <span className="font-medium text-slate-700">{d.name}</span>
              </div>
              <span className="font-semibold text-slate-900 font-mono">
                {d.value} ({d.percentage}%)
              </span>
            </div>
          ))}
        </div>
      </div>

      {/* Confidence Histogram (0% - 100%) */}
      <div className="p-5 sm:p-6 rounded-xl bg-white border border-slate-200 flex flex-col justify-between">
        <div className="flex items-center justify-between mb-3">
          <div>
            <h3 className="font-semibold text-slate-900 text-sm sm:text-base">
              Phân bố mức độ tự tin (Confidence Histogram)
            </h3>
          </div>
          <TrendingUp className="w-4 h-4 text-slate-400" />
        </div>

        <div className="h-60 w-full min-w-0">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={confidenceHistogram} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f1f5f9" />
              <XAxis dataKey="range" tick={{ fontSize: 11, fill: "#64748b" }} />
              <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: "#64748b" }} />
              <Tooltip
                formatter={(value: any) => [`${value} bình luận`, "Số lượng"]}
                contentStyle={{
                  borderRadius: "0.5rem",
                  border: "1px solid #e2e8f0",
                  fontSize: "0.75rem",
                }}
              />
              <Bar dataKey="count" fill="#2563eb" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="mt-3 pt-3 border-t border-slate-100 text-xs text-slate-600 flex items-center justify-between">
          <span>Tổng số mẫu trong histogram:</span>
          <span className="font-semibold text-blue-700 font-mono">
            {confidenceHistogram.reduce((acc, b) => acc + b.count, 0)} / {total_count} (100% bao phủ)
          </span>
        </div>
      </div>
    </div>
  );
};

export const AnalyticsDashboardContent: React.FC<{
  batchData: BatchPredictResponse;
  onNavigate: (tab: ViewTab) => void;
}> = ({ batchData, onNavigate }) => {
  return (
    <div className="space-y-6 sm:space-y-8 animate-fade-in pb-12">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-xl sm:text-2xl font-bold text-slate-900 tracking-tight flex items-center gap-2">
            <BarChart3 className="w-5 h-5 text-blue-600" />
            <span>Thống Kê & Phân Tích Phân Phối Batch</span>
          </h1>
          <p className="text-xs text-slate-500 mt-0.5">
            Tổng hợp dữ liệu thống kê từ {batchData.total_count.toLocaleString()} bình luận vừa được phân loại.
          </p>
        </div>
        <button
          onClick={() => onNavigate("batch")}
          className="inline-flex items-center gap-1.5 text-xs font-semibold px-3 py-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 transition cursor-pointer self-start sm:self-auto border border-slate-200"
        >
          <span>Quay lại Bảng Batch</span>
          <ArrowRight className="w-3.5 h-3.5" />
        </button>
      </div>

      <BatchStatisticsSection batchData={batchData} />
      <BatchChartsSection batchData={batchData} />
    </div>
  );
};

export const AnalyticsView: React.FC<AnalyticsViewProps> = ({
  batchData,
  onNavigate,
}) => {
  if (!batchData || !batchData.results || batchData.results.length === 0) {
    return <EmptyAnalyticsView onNavigate={onNavigate} />;
  }

  return <AnalyticsDashboardContent batchData={batchData} onNavigate={onNavigate} />;
};

export default AnalyticsView;
