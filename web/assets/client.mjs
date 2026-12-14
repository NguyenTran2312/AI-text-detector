// Transport and response contracts. No storage, logging, preprocessing or retries.
export const DEFAULT_LIMIT = 20_000;
export const characterCount = (text) => Array.from(text).length;

const messages = {
  invalid_input: "Nhập văn bản không rỗng, trong giới hạn ký tự cho phép.",
  invalid_request: "API từ chối đầu vào. Kiểm tra độ dài và nội dung trước khi thử lại.",
  inference_busy: "GPU đang bận. Chờ một lát rồi chọn phân tích lại; nội dung chưa được xếp hàng.",
  inference_unavailable: "Model chưa sẵn sàng hoặc đã gặp lỗi. Kiểm tra API local rồi kết nối lại.",
  timeout: "Hết thời gian chờ. GPU có thể vẫn đang xử lý; chờ trước khi thử lại.",
  network: "Không kết nối được API local. Kiểm tra server đã khởi động rồi thử lại.",
  too_large: "Nội dung gửi vượt giới hạn kích thước của API. Hãy rút ngắn văn bản.",
  origin: "Trang và API phải được mở trên cùng địa chỉ local, gồm cả port.",
  package_changed: "Artifact hoặc ngưỡng đã thay đổi giữa các lần gọi. Kết nối lại trước khi phân tích.",
  invalid_response: "Phản hồi API không đúng hợp đồng. Không hiển thị score; hãy kiểm tra server.",
  service: "API chưa xử lý được yêu cầu. Kiểm tra kết nối rồi thử lại.",
};
export class ApiError extends Error {
  constructor(code) { super(messages[code] || messages.service); this.code = code; }
}

export function validateText(text, limit = DEFAULT_LIMIT) {
  if (typeof text !== "string" || !text.trim() || characterCount(text) > limit) throw new ApiError("invalid_input");
  return text;
}
const hash = (value) => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
const positive = (value) => Number.isSafeInteger(value) && value > 0;
const validRule = (value) => (value.threshold_mode === "threshold" && typeof value.threshold === "number" && Number.isFinite(value.threshold) && value.threshold >= 0 && value.threshold <= 1) || (value.threshold_mode === "reject_all" && value.threshold === null);

export function validateReady(value) {
  if (!value || value.status !== "ready" || !hash(value.artifact_id) || !hash(value.model_hash) ||
      !positive(value.max_len) || !positive(value.max_text_chars) || value.max_text_chars > DEFAULT_LIMIT ||
      typeof value.busy !== "boolean" || !validRule(value)) throw new ApiError("invalid_response");
  return value;
}

export function validatePrediction(value, ready) {
  if (!value || typeof value.score !== "number" || !Number.isFinite(value.score) || value.score < 0 || value.score > 1 ||
      ![0, 1].includes(value.prediction) || value.label !== (value.prediction ? "machine" : "human") ||
      typeof value.request_id !== "string" || !value.request_id || !validRule(value) ||
      !positive(value.input_tokens) || !positive(value.processed_tokens) ||
      value.processed_tokens !== Math.min(value.input_tokens, ready.max_len) ||
      value.truncated !== (value.input_tokens > ready.max_len) ||
      !Array.isArray(value.warnings) || value.warnings.some((item) => typeof item !== "string")) throw new ApiError("invalid_response");
  if (value.artifact_id !== ready.artifact_id || value.model_hash !== ready.model_hash ||
      value.threshold !== ready.threshold || value.threshold_mode !== ready.threshold_mode) throw new ApiError("package_changed");
  const expected = value.threshold_mode === "reject_all" ? 0 : Number(value.score >= value.threshold);
  if (value.prediction !== expected) throw new ApiError("invalid_response");
  return value;
}

export async function fetchJson(path, options = {}, { fetchImpl = globalThis.fetch, timeoutMs = 45_000 } = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetchImpl(path, { ...options, signal: controller.signal, cache: "no-store", credentials: "omit", mode: "same-origin" });
    let value;
    try { value = await response.json(); } catch { throw new ApiError(response.ok ? "invalid_response" : response.status === 503 ? "service" : "invalid_response"); }
    if (!response.ok) {
      const code = value?.error?.code;
      throw new ApiError(response.status === 413 ? "too_large" : response.status === 403 ? "origin" : Object.hasOwn(messages, code) ? code : "service");
    }
    return value;
  } catch (error) {
    if (controller.signal.aborted) throw new ApiError("timeout");
    if (error instanceof ApiError) throw error;
    throw new ApiError("network");
  } finally { clearTimeout(timer); }
}
export async function getReady(options) { return validateReady(await fetchJson("/readyz", {}, { timeoutMs: 8_000, ...options })); }
export async function predictText(text, ready, options) {
  validateText(text, ready.max_text_chars);
  return validatePrediction(await fetchJson("/v1/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) }, options), ready);
}

export function decisionCopy(value) {
  if (value.threshold_mode === "reject_all") return "Rule reject_all đang áp dụng: trả nhãn human cho mọi score.";
  return value.prediction ? "Score đạt hoặc vượt ngưỡng đã khóa. Đây chỉ là nhãn phân loại của model." : "Score thấp hơn ngưỡng đã khóa. Kết quả này không chứng minh văn bản do người viết.";
}
