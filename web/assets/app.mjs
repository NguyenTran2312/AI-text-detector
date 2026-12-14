import { ApiError, DEFAULT_LIMIT, characterCount, getReady, predictText, validateText } from "./client.mjs";
import { presentResult } from "./presentation.mjs";

const $ = (id) => document.getElementById(id);
const text = $("input-text");
let ready = null;
let pending = false;
let connecting = false;

function controls() {
  const limit = ready?.max_text_chars ?? DEFAULT_LIMIT;
  const count = characterCount(text.value);
  $("char-count").textContent = `${count.toLocaleString("vi-VN")} / ${limit.toLocaleString("vi-VN")} ký tự`;
  $("char-count").classList.toggle("over-limit", count > limit);
  $("analyze-button").disabled = pending || connecting || !ready || !text.value.trim() || count > limit;
  $("analyze-button").textContent = pending ? "Đang kiểm tra…" : "Kiểm tra văn bản";
  $("clear-button").disabled = pending || !text.value;
  $("reconnect-button").disabled = pending || connecting;
  text.disabled = pending;
  $("analyze-form").setAttribute("aria-busy", String(pending));
}
function hideResult() {
  $("result-content").hidden = true;
  $("empty-result").hidden = false;
  $("submitted-preview").textContent = "";
  $("submitted-count").textContent = "";
  document.querySelectorAll(".trace-details, .text-preview").forEach((details) => { details.open = false; });
}
function showError(error) {
  const message = error instanceof ApiError ? error.message : "Không xử lý được yêu cầu. Vui lòng thử lại.";
  $("input-error").textContent = message;
  $("input-error").hidden = false;
  $("analysis-status").textContent = "Chưa kiểm tra được văn bản. Xem thông báo ở ô nhập.";
}
function setConnection(value) {
  $("connection-dot").classList.toggle("ready", Boolean(value));
  $("connection-state").textContent = value ? (value.busy ? "Bộ dò đang bận" : "Sẵn sàng kiểm tra") : "Chưa kết nối bộ dò";
  $("connection-description").textContent = value ? "Xử lý trên máy của bạn" : "Kiểm tra máy chủ local rồi thử lại";
}
async function connect() {
  if (pending || connecting) return;
  connecting = true;
  ready = null;
  hideResult();
  $("input-error").hidden = true;
  $("analysis-status").textContent = "Đang kết nối bộ dò…";
  controls();
  try {
    ready = await getReady();
    $("input-help").textContent = `Bộ dò đọc tối đa ${ready.max_len} tokens. Văn bản dài có thể chỉ được kiểm tra phần đầu.`;
    $("analysis-status").textContent = "Thêm văn bản để bắt đầu kiểm tra.";
  } catch (error) { showError(error); }
  finally { connecting = false; setConnection(ready); controls(); }
}
function renderResult(value, submitted) {
  const display = presentResult(value);
  $("empty-result").hidden = true;
  $("result-content").hidden = false;
  $("threshold-value").textContent = value.threshold === null ? "reject_all (không có ngưỡng số)" : String(value.threshold);
  $("decision-label").textContent = display.headline;
  $("decision-detail").textContent = display.detail;
  $("scope-value").textContent = display.scope;
  $("scope-value").dataset.partial = String(value.truncated);
  $("processed-value").textContent = display.processed;
  $("truncation-alert").hidden = !value.truncated;
  $("truncation-detail").textContent = display.truncation;
  $("full-score-detail").textContent = String(value.score);
  $("token-detail").textContent = `${value.processed_tokens} / ${value.input_tokens} tokens`;
  $("submitted-preview").textContent = submitted;
  $("submitted-count").textContent = `${characterCount(submitted).toLocaleString("vi-VN")} ký tự`;
  $("analysis-status").textContent = value.truncated ? "Đã kiểm tra phần đầu văn bản." : "Đã kiểm tra xong văn bản của bạn.";
  const heading = $("results-title");
  heading.focus({ preventScroll: true });
  heading.scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
}

text.addEventListener("input", () => {
  hideResult();
  $("input-error").hidden = true;
  $("analysis-status").textContent = "Văn bản đã thay đổi. Chọn kiểm tra để xem kết quả mới.";
  controls();
});
$("clear-button").addEventListener("click", () => {
  text.value = "";
  hideResult();
  $("input-error").hidden = true;
  $("analysis-status").textContent = "Đã xóa văn bản và kết quả.";
  controls();
  text.focus();
});
$("reconnect-button").addEventListener("click", connect);
$("analyze-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (pending || connecting || !ready) return;
  const submitted = text.value;
  try { validateText(submitted, ready.max_text_chars); }
  catch (error) { showError(error); return; }
  pending = true;
  hideResult();
  $("input-error").hidden = true;
  $("analysis-status").textContent = "Đang kiểm tra văn bản của bạn…";
  controls();
  try { renderResult(await predictText(submitted, ready), submitted); }
  catch (error) {
    showError(error);
    if (["network", "inference_unavailable", "package_changed", "invalid_response"].includes(error.code)) { ready = null; setConnection(null); }
  } finally { pending = false; controls(); }
});
// The app keeps input/results only in page memory, never persistent browser storage.
text.value = "";
controls();
connect();
