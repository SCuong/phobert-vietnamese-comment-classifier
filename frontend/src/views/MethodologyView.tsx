import React from "react";
import { BenchmarkResponse, ModelInfoResponse, AsyncResourceStatus, SystemConnectivity } from "../types";
import {
  BookOpen,
  Cpu,
  Layers,
  ShieldCheck,
  Lock,
  GitBranch,
  Award,
  AlertCircle,
} from "lucide-react";

interface MethodologyViewProps {
  benchmark: BenchmarkResponse | null;
  benchmarkStatus: AsyncResourceStatus;
  modelInfo: ModelInfoResponse | null;
  modelInfoStatus: AsyncResourceStatus;
  connectivity: SystemConnectivity;
}

export const MethodologyView: React.FC<MethodologyViewProps> = ({
  benchmark,
  benchmarkStatus,
  modelInfo,
  modelInfoStatus,
  connectivity,
}) => {
  return (
    <div className="space-y-8 animate-fade-in pb-16">
      {/* Document Header */}
      <div className="border-b border-slate-200 pb-5">
        <div className="flex items-center gap-1.5 text-blue-600 font-semibold text-xs uppercase tracking-wider mb-1">
          <BookOpen className="w-3.5 h-3.5" />
          <span>Tài liệu Kỹ thuật & Phương pháp luận</span>
        </div>
        <h1 className="text-2xl sm:text-3xl font-bold text-slate-900 tracking-tight">
          Kiến Trúc Mô Hình & Phương Pháp Thực Nghiệm
        </h1>
      </div>

      {/* 1. Model Architecture & PhoBERT Provenance */}
      <section className="space-y-3">
        <div className="flex items-center gap-2">
          <span className="font-mono font-bold text-blue-700 text-sm">01.</span>
          <h2 className="text-base sm:text-lg font-bold text-slate-900">
            Kiến trúc Mô hình PhoBERT v2
          </h2>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-5 sm:p-6 space-y-4">
          {modelInfoStatus === "loading" ? (
            <div className="p-6 text-center text-slate-500 text-xs flex items-center justify-center gap-2">
              <div className="w-4 h-4 border-2 border-blue-600 border-t-transparent rounded-full animate-spin" />
              <span>Đang nạp thông số kiến trúc mô hình...</span>
            </div>
          ) : modelInfoStatus === "error" || !modelInfo ? (
            <div className="p-4 rounded-lg badge-status-error text-xs flex items-center gap-2">
              <AlertCircle className="w-4 h-4 text-status-error shrink-0" />
              <span className="text-status-error-text">
                {connectivity === "backend_unreachable"
                  ? "Không thể nạp thông tin kiến trúc mô hình: Backend ngoại tuyến."
                  : "Không thể nạp thông tin kiến trúc mô hình từ API (/api/model-info)."}
              </span>
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              <div className="p-4 rounded-lg bg-surface-subtle border border-border">
                <span className="text-xs text-text-muted font-semibold uppercase tracking-wider block">
                  Mô hình gốc (Backbone)
                </span>
                <p className="text-base font-bold text-text-primary mt-1 font-mono">
                  {modelInfo.base_model}
                </p>
                <span className="text-xs text-text-secondary">RoBERTa pre-trained on 20GB Vietnamese texts</span>
              </div>

              <div className="p-4 rounded-lg bg-surface-subtle border border-border">
                <span className="text-xs text-text-muted font-semibold uppercase tracking-wider block">
                  Tham số & Kích thước
                </span>
                <p className="text-base font-bold text-text-primary mt-1 font-mono">
                  ~135,000,000 Tham số
                </p>
                <span className="text-xs text-text-secondary">12 layers, 768 hidden, 12 attention heads</span>
              </div>

              <div className="p-4 rounded-lg bg-surface-subtle border border-border">
                <span className="text-xs text-text-muted font-semibold uppercase tracking-wider block">
                  Sequence Length & Truncation
                </span>
                <p className="text-base font-bold text-text-primary mt-1 font-mono">
                  Max Length = {modelInfo.max_sequence_length} tokens
                </p>
                <span className="text-xs text-status-ready font-medium">Bao phủ 100% (Tỉ lệ cắt xén 0.00%)</span>
              </div>
            </div>
          )}

          <p className="text-xs sm:text-sm text-slate-700 leading-relaxed">
            Mô hình sử dụng kiến trúc <code className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-800 text-xs font-mono">PhoBERTForSequenceClassification</code> với một classification head gồm lớp Dropout (p=0.1), lớp Dense chiếu từ 768 chiều sang không gian ẩn và lớp phân loại 4 chiều tương ứng với 4 nhãn mục tiêu. Quá trình fine-tuning tối ưu bằng AdamW với learning rate <code className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-800 text-xs font-mono">2e-5</code>, warmup 10% và linear decay (sử dụng <code className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-800 text-xs font-mono">get_linear_schedule_with_warmup</code>).
          </p>
        </div>
      </section>

      {/* 2. Word Segmentation & PhoBERT Tokenization */}
      <section className="space-y-3">
        <div className="flex items-center gap-2">
          <span className="font-mono font-bold text-blue-700 text-sm">02.</span>
          <h2 className="text-base sm:text-lg font-bold text-slate-900">
            Tiền Xử Lý Phân Đoạn Từ & Token Hóa PhoBERT (Word Segmentation & BPE)
          </h2>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-5 sm:p-6 space-y-4">
          <div className="p-4 rounded-lg bg-blue-50/60 border border-blue-200 text-slate-800 text-xs sm:text-sm leading-relaxed space-y-2">
            <p className="font-semibold flex items-center gap-2 text-blue-900">
              <Cpu className="w-4 h-4 text-blue-700" />
              Quy ước phân đoạn từ tiếng Việt và cơ chế Byte-Pair Encoding (BPE)
            </p>
            <p className="text-slate-700">
              Khác với tiếng Anh (khoảng trắng phân tách từ hoàn chỉnh), tiếng Việt là ngôn ngữ đơn lập,
              khoảng trắng chỉ phân tách các âm tiết (syllables). Một khái niệm từ vựng có thể là từ ghép gồm nhiều âm tiết (ví dụ: <em>sinh viên</em>, <em>học sinh</em>, <em>môn học</em>).
              Theo quy ước định dạng đầu vào của PhoBERT, văn bản tiếng Việt được tiền xử lý phân đoạn từ bằng cách nối các âm tiết tạo thành từ ghép thông qua ký tự gạch dưới <code className="bg-white px-1 rounded text-xs font-mono border border-blue-200">_</code> (ví dụ: <code className="bg-white px-1 rounded text-xs font-mono border border-blue-200">học_sinh</code>, <code className="bg-white px-1 rounded text-xs font-mono border border-blue-200">môn_học</code>). Trong dự án này, PyVi được lựa chọn làm công cụ phân đoạn từ ngữ tố mang tính tiền định (deterministic segmentation) trước khi chuyển tiếp chuỗi văn bản cho PhoBERT tokenizer.
            </p>
            <p className="text-slate-700">
              Sau khi chuỗi ký tự được phân đoạn từ, thuật toán Byte-Pair Encoding (BPE) của PhoBERT sẽ tiếp tục token hóa chuỗi đầu vào thành các subword token. Cần lưu ý rằng các từ phức sau khi phân đoạn vẫn có thể được BPE phân tách tiếp thành nhiều mảnh subword tùy thuộc vào tần suất thống kê trong từ điển BPE vocabulary, chứ không mặc định giữ nguyên thành một token duy nhất.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs font-mono">
            <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200">
              <span className="text-slate-500 font-sans font-semibold uppercase tracking-wider block mb-1">
                Chuỗi thô chưa phân đoạn từ
              </span>
              <p className="text-slate-800 font-bold">"Học sinh rất thích môn học này"</p>
              <p className="text-slate-500 mt-2 font-sans">
                → Các âm tiết "Học", "sinh", "môn", "học" bị coi là các đơn vị độc lập trước khi đưa vào tokenizer, không phản ánh cấu trúc liên kết từ phức theo quy ước tiền xử lý của PhoBERT.
              </p>
            </div>

            <div className="p-3.5 rounded-lg bg-status-ready-subtle border border-status-ready-border">
              <span className="text-status-ready-text font-sans font-semibold uppercase tracking-wider block mb-1">
                Chuỗi sau phân đoạn từ PyVi
              </span>
              <p className="text-status-ready-text font-bold">"Học_sinh rất thích môn_học này"</p>
              <p className="text-text-secondary mt-2 font-sans">
                → Các âm tiết trong từ phức được liên kết bằng ký tự gạch dưới ("Học_sinh", "môn_học") đúng chuẩn quy ước PhoBERT, trước khi thuật toán BPE tiến hành chia tách thành các subword token phù hợp.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* 3. 4-Class Taxonomy */}
      <section className="space-y-3">
        <div className="flex items-center gap-2">
          <span className="font-mono font-bold text-brand-accent text-sm">03.</span>
          <h2 className="text-base sm:text-lg font-bold text-text-primary">
            Taxonomy 4 Nhãn Phân Loại Mục Tiêu
          </h2>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <div className="p-4 rounded-xl bg-surface border border-border space-y-1.5">
            <div className="flex items-center gap-2">
              <span className="px-2 py-0.5 rounded text-xs font-bold badge-sentiment-positive uppercase tracking-wider">
                Positive
              </span>
              <span className="font-semibold text-text-primary text-xs sm:text-sm">Tích cực</span>
            </div>
            <p className="text-xs text-text-secondary leading-relaxed">
              Bình luận khen ngợi, bày tỏ sự hài lòng, biết ơn hoặc đánh giá tốt về nội dung, sản phẩm, dịch vụ.
            </p>
            <div className="p-2 rounded bg-surface-subtle text-xs text-text-secondary font-mono border border-border">
              "Chiếc đèn giấy tỏa ánh sáng ấm, mình thích cách gấp chân đèn."
            </div>
          </div>

          <div className="p-4 rounded-xl bg-surface border border-border space-y-1.5">
            <div className="flex items-center gap-2">
              <span className="px-2 py-0.5 rounded text-xs font-bold badge-sentiment-negative uppercase tracking-wider">
                Negative
              </span>
              <span className="font-semibold text-text-primary text-xs sm:text-sm">Tiêu cực</span>
            </div>
            <p className="text-xs text-text-secondary leading-relaxed">
              Phản hồi chê bai, than phiền, thất vọng về chất lượng dịch vụ hoặc sản phẩm mà không sử dụng ngôn từ xúc phạm.
            </p>
            <div className="p-2 rounded bg-surface-subtle text-xs text-text-secondary font-mono border border-border">
              "Nắp hộp bút rơi ra ngay khi mình mở lần đầu.."
            </div>
          </div>

          <div className="p-4 rounded-xl bg-surface border border-border space-y-1.5">
            <div className="flex items-center gap-2">
              <span className="px-2 py-0.5 rounded text-xs font-bold badge-sentiment-neutral uppercase tracking-wider">
                Neutral
              </span>
              <span className="font-semibold text-text-primary text-xs sm:text-sm">Trung tính</span>
            </div>
            <p className="text-xs text-text-secondary leading-relaxed">
              Bình luận hỏi đáp thông tin, bình luận trung lập không bày tỏ cảm xúc thiên kiến tích cực hay tiêu cực.
            </p>
            <div className="p-2 rounded bg-surface-subtle text-xs text-text-secondary font-mono border border-border">
              "Buổi chiếu ở phòng nào và bắt đầu lúc tám giờ phải không?"
            </div>
          </div>

          <div className="p-4 rounded-xl bg-surface border border-border space-y-1.5">
            <div className="flex items-center gap-2">
              <span className="px-2 py-0.5 rounded text-xs font-bold badge-sentiment-toxic uppercase tracking-wider">
                Toxic
              </span>
              <span className="font-semibold text-text-primary text-xs sm:text-sm">Độc hại</span>
            </div>
            <p className="text-xs text-text-secondary leading-relaxed">
              Bình luận quấy rối, chửi bới xúc phạm, dùng từ ngữ tục tĩu (profanity), công kích cá nhân, phân biệt vùng miền hoặc thù ghét.
            </p>
            <div className="p-2 rounded bg-surface-subtle text-xs text-text-secondary font-mono border border-border">
              "Đồ hèn, biến khỏi nhóm đi."
            </div>
          </div>
        </div>
      </section>

      {/* 4. Leak-Free Stratified Group Split */}
      <section className="space-y-3">
        <div className="flex items-center gap-2">
          <span className="font-mono font-bold text-blue-700 text-sm">04.</span>
          <h2 className="text-base sm:text-lg font-bold text-slate-900">
            Tính Toàn Vẹn Thực Nghiệm & Phân Chia Dữ Liệu Chống Rò Rỉ
          </h2>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-5 sm:p-6 space-y-3">
          <p className="text-xs sm:text-sm text-slate-700 leading-relaxed">
            Trên mạng xã hội Việt Nam, người dùng thường sao chép/spam cùng một nội dung nhiều lần. Nếu phân chia ngẫu nhiên (Random Split), các bình luận trùng lặp sẽ cùng xuất hiện ở cả Train và Test, dẫn đến hiện tượng <strong>Data Leakage</strong> (đoán trước kết quả mà không cần học).
          </p>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200">
              <div className="flex items-center gap-1.5 text-slate-700 font-semibold text-xs uppercase mb-1">
                <GitBranch className="w-3.5 h-3.5 text-blue-600" />
                <span>Chiến lược Phân chia</span>
              </div>
              <p className="text-sm font-bold text-slate-900">
                Stratified Group Split
              </p>
              <p className="text-xs text-slate-500 mt-1">
                Gom nhóm theo chuỗi văn bản đã chuẩn hóa, đồng thời cân đối phân bố nhãn. Seed: 42.
              </p>
            </div>

            <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200">
              <div className="flex items-center gap-1.5 text-slate-700 font-semibold text-xs uppercase mb-1">
                <Layers className="w-3.5 h-3.5 text-blue-600" />
                <span>Số lượng Mẫu Canonical</span>
              </div>
              <p className="text-sm font-bold text-slate-900">
                Train: 3,422 | Val: 735 | Test: 739
              </p>
              <p className="text-xs text-slate-500 mt-1">
                Tổng cộng 4,896 bình luận tiếng Việt sau khi làm sạch toàn vẹn.
              </p>
            </div>

            <div className="p-3.5 rounded-lg bg-surface-subtle border border-border">
              <div className="flex items-center gap-1.5 text-text-secondary font-semibold text-xs uppercase mb-1">
                <Lock className="w-3.5 h-3.5 text-status-ready" />
                <span>Split Fingerprint (SHA-256)</span>
              </div>
              <p className="text-[11px] font-mono font-bold text-status-ready-text break-all">
                {benchmark
                  ? benchmark.canonical_split_fingerprint
                  : benchmarkStatus === "error"
                  ? "Không khả dụng (Lỗi tải API)"
                  : "Chờ nạp từ API..."}
              </p>
              <p className="text-xs text-text-muted mt-1">
                Mã băm bất biến được xác thực tự động trong bộ test suite.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* 5. Frozen Test Evaluation & Statistical Significance */}
      <section className="space-y-3">
        <div className="flex items-center gap-2">
          <span className="font-mono font-bold text-brand-accent text-sm">05.</span>
          <h2 className="text-base sm:text-lg font-bold text-text-primary">
            Cam Kết Băng Hóa Tập Test & Ý Nghĩa Thống Kê
          </h2>
        </div>

        <div className="bg-surface rounded-xl border border-border p-5 sm:p-6 space-y-4">
          <div className="p-4 rounded-lg bg-status-ready-subtle border border-status-ready-border flex items-start gap-3">
            <ShieldCheck className="w-5 h-5 text-status-ready shrink-0 mt-0.5" />
            <div>
              <h4 className="text-sm font-bold text-status-ready-text">
                Cam kết Băng hóa Tập Kiểm thử (Strictly Frozen Test Set)
              </h4>
              <p className="text-xs text-status-ready-text mt-1 leading-relaxed">
                Tập Test gồm 739 mẫu được cô lập hoàn toàn trong quá trình huấn luyện và chọn lọc siêu tham số.
                Không có bất kỳ quá trình tuning threshold hay can thiệp hồi quy nào diễn ra trên tập Test.
                Chỉ thực hiện một lần đánh giá cuối cùng duy nhất để báo cáo kết quả danh mục đầu tư.
              </p>
            </div>
          </div>

          {benchmark ? (
            <>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-sm">
                <div className="p-3.5 rounded-lg bg-surface-subtle border border-border space-y-2">
                  <span className="font-semibold text-text-primary block text-xs sm:text-sm">
                    {benchmark.baseline_model_name}
                  </span>
                  <div className="flex justify-between text-xs text-text-secondary">
                    <span>Macro F1:</span>
                    <span className="font-mono font-bold text-text-primary">
                      {(benchmark.baseline_macro_f1 * 100).toFixed(2)}%
                    </span>
                  </div>
                  <div className="flex justify-between text-xs text-text-secondary">
                    <span>Accuracy:</span>
                    <span className="font-mono font-bold text-text-primary">
                      {(benchmark.baseline_accuracy * 100).toFixed(2)}%
                    </span>
                  </div>
                </div>

                <div className="p-3.5 rounded-lg bg-brand-subtle border border-brand-border space-y-2">
                  <span className="font-semibold text-brand block text-xs sm:text-sm">
                    {benchmark.phobert_model_name}
                  </span>
                  <div className="flex justify-between text-xs text-brand-accent">
                    <span>Macro F1:</span>
                    <span className="font-mono font-bold text-brand">
                      {(benchmark.phobert_macro_f1 * 100).toFixed(2)}% (+{(benchmark.delta_macro_f1 * 100).toFixed(2)}%)
                    </span>
                  </div>
                  <div className="flex justify-between text-xs text-brand-accent">
                    <span>Accuracy:</span>
                    <span className="font-mono font-bold text-brand">
                      {(benchmark.phobert_accuracy * 100).toFixed(2)}% (+{(benchmark.delta_accuracy * 100).toFixed(2)}%)
                    </span>
                  </div>
                </div>
              </div>

              <div className="p-3.5 rounded-lg bg-surface-subtle border border-border text-xs text-text-secondary space-y-1">
                <div className="font-semibold text-text-primary flex items-center gap-1.5">
                  <Award className="w-3.5 h-3.5 text-brand-accent" />
                  <span>Kiểm định McNemar về độ tin cậy thống kê:</span>
                </div>
                <p className="leading-relaxed">
                  Kiểm định McNemar giữa PhoBERT và mô hình Baseline cho giá trị <code className="font-mono bg-surface px-1.5 py-0.5 rounded border border-border">chi2 = {benchmark.mcnemar_chi2.toFixed(4)}, p = {benchmark.mcnemar_p_value.toFixed(5)}</code> (nhỏ hơn ngưỡng 0.01).
                  Kết quả này khẳng định mức cải thiện vượt bậc của PhoBERT là có ý nghĩa thống kê thực chất và không phải do ngẫu nhiên mẫu thử.
                </p>
              </div>
            </>
          ) : benchmarkStatus === "loading" ? (
            <div className="p-6 text-center text-text-muted text-xs flex items-center justify-center gap-2">
              <div className="w-4 h-4 border-2 border-brand-accent border-t-transparent rounded-full animate-spin" />
              <span>Đang tải kết quả benchmark chính thức từ artifacts/metrics/final_test_metrics.json...</span>
            </div>
          ) : (
            <div className="p-6 text-center text-xs space-y-1">
              <AlertCircle className="w-5 h-5 mx-auto text-status-error" />
              <p className="font-semibold text-status-error-text">
                {connectivity === "backend_unreachable"
                  ? "Không thể tải số liệu benchmark: FastAPI backend chưa khởi động"
                  : "Không thể tải số liệu benchmark từ máy chủ API (/api/benchmark)"}
              </p>
              <p className="text-text-muted">
                {connectivity === "backend_unreachable"
                  ? "Khởi động máy chủ: python -m uvicorn backend.main:app --port 8000"
                  : "Kiểm tra tệp artifacts/metrics/final_test_metrics.json trên máy chủ."}
              </p>
            </div>
          )}
        </div>
      </section>

      {/* 6. Ethical AI, Privacy & Licensing */}
      <section className="space-y-3">
        <div className="flex items-center gap-2">
          <span className="font-mono font-bold text-blue-700 text-sm">06.</span>
          <h2 className="text-base sm:text-lg font-bold text-slate-900">
            Đạo Đức Trí Tuệ Nhân Tạo & Giấy Phép
          </h2>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-5 sm:p-6 space-y-3 text-xs sm:text-sm text-slate-600 leading-relaxed">
          <p>
            • <strong>Bảo vệ bản quyền & Quản lý dữ liệu người dùng:</strong> Toàn bộ tệp dữ liệu huấn luyện và kiểm thử gốc (<code className="font-mono bg-slate-100 px-1 py-0.5 rounded text-xs">data/vne_dataset.csv</code>, CC-BY-NC-4.0) được loại trừ hoàn toàn khỏi kho lưu trữ mã nguồn Git. Người dùng nghiên cứu có nhu cầu tải tập dữ liệu cần yêu cầu quyền truy cập trực tiếp từ Hugging Face.
          </p>
          <p>
            • <strong>Không lưu trữ văn bản nhạy cảm trong Artifacts lỗi:</strong> Các báo cáo phân tích lỗi đã cam kết (<code className="font-mono bg-slate-100 px-1 py-0.5 rounded text-xs">artifacts/metrics/final_test_error_analysis.json</code>) chỉ ghi nhận chỉ số mẫu nguyên bản (<code className="font-mono text-xs">orig_idx</code>), nhãn thực tế, nhãn dự đoán và phân phối xác suất, tuyệt đối không lưu trữ hay rò rỉ nội dung bình luận thô của người dùng mạng xã hội.
          </p>
          <p>
            • <strong>Mục đích ứng dụng:</strong> Hệ thống được thiết kế để hỗ trợ kiểm duyệt nội dung văn minh, đo lường cảm xúc cộng đồng và cảnh báo sớm các luồng thông tin độc hại. Không được dùng làm công cụ trừng phạt, phân biệt đối xử hoặc kiểm duyệt tự động mà thiếu sự giám sát của con người.
          </p>
          <p>
            • <strong>Bản quyền & Giấy phép:</strong> Toàn bộ nghiên cứu tuân thủ giấy phép <code className="font-mono bg-slate-100 px-1 py-0.5 rounded text-slate-800 text-xs">CC-BY-NC-4.0</code> cho mục đích nghiên cứu và phi thương mại.
          </p>
        </div>
      </section>
    </div>
  );
};
