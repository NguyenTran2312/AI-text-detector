// Display copy only. Classification and the frozen threshold stay in the API.
export function presentResult(value) {
  const rejectAll = value.threshold_mode === "reject_all";
  const above = value.prediction === 1;
  return {
    headline: above ? "AI" : "Human",
    detail: rejectAll
      ? "Quy tắc hiện tại trả nhãn Human cho mọi đầu vào. Điều này không xác nhận văn bản do người viết."
      : above
        ? "Bộ dò xếp phần văn bản đã đọc vào lớp AI. Văn bản do người viết vẫn có thể bị báo nhầm."
        : "Bộ dò xếp phần văn bản đã đọc vào lớp Human. Điều này không chứng minh văn bản hoàn toàn do người viết.",
    scope: value.truncated ? "Chỉ phần đầu" : "Toàn bộ đầu vào",
    processed: `${value.processed_tokens} tokens`,
    truncation: `Bộ dò đọc ${value.processed_tokens} / ${value.input_tokens} tokens. Phần còn lại chưa được phân tích; kết quả không đại diện cho toàn bộ bài.`,
  };
}
