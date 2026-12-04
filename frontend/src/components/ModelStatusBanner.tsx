import React from "react";
import { AlertCircle, FolderCheck, RefreshCw, Terminal } from "lucide-react";
import { HealthResponse, SystemConnectivity } from "../types";

interface ModelStatusBannerProps {
  connectivity: SystemConnectivity;
  health: HealthResponse | null;
  onRetry?: () => void;
}

export const ModelStatusBanner: React.FC<ModelStatusBannerProps> = ({
  connectivity,
  health,
  onRetry,
}) => {
  if (connectivity === "ready" || connectivity === "loading") {
    return null;
  }

  if (connectivity === "backend_unreachable") {
    return (
      <div className="mb-6 rounded-xl border border-status-error-border bg-status-error-subtle p-4 sm:p-5 text-text-primary">
        <div className="flex items-start gap-3">
          <div className="p-2 rounded-lg bg-status-error-border/60 text-status-error-text shrink-0 mt-0.5">
            <AlertCircle className="w-5 h-5 text-status-error" />
          </div>
          <div className="space-y-2 text-sm leading-relaxed flex-1 min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h4 className="font-semibold text-status-error-text text-sm sm:text-base">
                Không thể kết nối tới FastAPI Backend
              </h4>
              <span className="px-2 py-0.5 rounded text-[11px] font-semibold badge-status-error">
                Backend Offline
              </span>
            </div>
            <p className="text-status-error-text text-xs sm:text-sm">
              Giao diện web không thể kết nối tới máy chủ API tại{" "}
              <code className="font-mono bg-status-error-border/50 px-1 py-0.5 rounded text-status-error-text">
                http://127.0.0.1:8000
              </code>
              . Các tính năng suy luận và benchmark tạm thời gián đoạn cho đến khi máy chủ được khởi động.
            </p>
            <div className="bg-surface rounded-lg p-3 border border-status-error-border/80">
              <div className="flex items-center gap-2 font-medium text-text-secondary mb-1.5 text-xs">
                <Terminal className="w-3.5 h-3.5 text-status-error" />
                <span>Vui lòng khởi động backend server bằng lệnh sau:</span>
              </div>
              <code className="block font-mono text-xs bg-slate-900 text-status-ready p-2.5 rounded border border-slate-700 overflow-x-auto">
                python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
              </code>
            </div>
            {onRetry && (
              <button
                onClick={onRetry}
                className="mt-1 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-status-error-border/70 hover:bg-status-error-border text-status-error-text text-xs font-medium transition cursor-pointer"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                <span>Thử kết nối lại</span>
              </button>
            )}
          </div>
        </div>
      </div>
    );
  }

  // connectivity === "checkpoint_missing"
  return (
    <div className="mb-6 rounded-xl border border-status-warning-border bg-status-warning-subtle p-4 sm:p-5 text-text-primary">
      <div className="flex items-start gap-3">
        <div className="p-2 rounded-lg bg-status-warning-border/60 text-status-warning-text shrink-0 mt-0.5">
          <AlertCircle className="w-5 h-5 text-status-warning" />
        </div>
        <div className="space-y-2 text-sm leading-relaxed flex-1 min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h4 className="font-semibold text-status-warning-text text-sm sm:text-base">
              Yêu cầu đặt Checkpoint mô hình PhoBERT
            </h4>
            <span className="px-2 py-0.5 rounded text-[11px] font-semibold badge-status-warning">
              Chế độ Ngoại Tuyến / Offline Contract
            </span>
          </div>
          <p className="text-status-warning-text text-xs sm:text-sm">
            Theo quy chuẩn quản trị dự án, các tệp trọng số lớn (~540MB{" "}
            <code className="font-mono bg-status-warning-border/50 px-1 py-0.5 rounded">model.safetensors</code>) và tài nguyên từ điển BPE không được lưu trữ trên Git repository.
          </p>
          <div className="bg-surface rounded-lg p-3 border border-status-warning-border/80">
            <div className="flex items-center gap-2 font-medium text-text-secondary mb-1.5 text-xs">
              <FolderCheck className="w-3.5 h-3.5 text-status-ready" />
              <span>Vui lòng đặt các tệp checkpoint đầy đủ vào thư mục sau:</span>
            </div>
            <code className="block font-mono text-xs bg-slate-900 text-status-ready p-2.5 rounded border border-slate-700 overflow-x-auto">
              artifacts/model/phobert_best/
              <br />├── model.safetensors
              <br />├── config.json
              <br />├── vocab.txt
              <br />├── bpe.codes
              <br />└── tokenizer_config.json
            </code>
          </div>
          {health?.missing_files && health.missing_files.length > 0 && (
            <p className="text-xs text-status-warning-text font-medium">
              Các tệp hiện còn thiếu: <span className="font-mono font-bold">{health.missing_files.join(", ")}</span>
            </p>
          )}
          {onRetry && (
            <button
              onClick={onRetry}
              className="mt-1 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-status-warning-border/70 hover:bg-status-warning-border text-status-warning-text text-xs font-medium transition cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>Kiểm tra lại trạng thái</span>
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
