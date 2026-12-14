# UI Human/AI — review sau đánh giá RAID

Ngày: **2026-12-13**. Đây là **tự review**, không phải independent review.

## Thứ tự và phạm vi

1. Hoàn tất [RAID clean probe 16.000 mẫu](RAID_CLEAN_EXTERNAL_EVALUATION.md), kiểm
   tra metrics từ scores lưu, giữ nguyên checkpoint/ngưỡng; UI được kiểm tra
   không đổi trong lúc evaluation.
2. Sau khi RAID hoàn tất mới sửa frontend. Không thay threshold hoặc model để
   làm kết quả đẹp hơn. RAID FPR46,03%/recall65,84% là giới hạn performance đã quan sát.
3. Sửa cách hiển thị, chạy focused tests và review browser.

## Thay đổi

- Nhãn **Human/AI** lớn thay cho đồng hồ score; ghi rõ đây là nhãn dự đoán của bộ
  dò, không phải kết luận tác giả. Nhãn dựa trên `prediction` đã qua contract
  validation, không so score với 0.5 hoặc score làm tròn ở frontend.
- Score và threshold chỉ trong details đóng mặc định; số liệu gốc không đổi.
- Bỏ request/model/artifact IDs và hash khỏi markup/controller rendering.
  API/client vẫn kiểm tra integrity nội bộ, không đưa metadata đó lên giao diện.
- Giữ cảnh báo truncation nổi bật, phạm vi đọc, preview nguyên văn và clear/edit.
- Với reject_all, vẫn hiện nhãn Human theo API nhưng giải thích rule luôn trả
  Human; không mô tả đó là bằng chứng về authorship.
- Có cảnh báo bộ dò có thể báo nhầm. Thay UI không khắc phục failures trên RAID.

## Tests đã chạy

- **18 Python API/web tests pass**, 0.841 giây, gồm test nhãn ngoài details,
  score/ngưỡng trong details và không còn các trường hash/ID trên trang.
- **15 JavaScript tests pass**, gồm đúng case người dùng: score 0.8213648200035095,
  cutoff 0.969521701335907, prediction0 → **Human**. Case gần cutoff, AI, reject_all,
  truncation, contract drift, busy/network/timeout cũng được giữ kiểm tra.
- `node --check web/assets/app.mjs`, `git diff --check` pass.
- **3 evaluation checks pass** trước scoring RAID; full regression/training suite
  không chạy lại vì backend/training không đổi.

## Browser và kiểm tra cuối

**PASS với package GPU thật**, không fake backend trong browser QA:

- Case Human lấy từ cohort đã đánh giá, chọn chỉ để kiểm tra cách trình bày:
  API single-request score **0.8101483583450317**, nhãn chính **Human**; score và
  cutoff đóng mặc định, mở details mới thấy. Không coi case được chọn này là
  performance estimate mới. Case score0.821 của người dùng được kiểm bằng unit test.
- Synthetic AI case hiển thị **AI** lớn; score/ngưỡng tiếp tục ẩn trong details.
- Không còn Request ID / Artifact ID / Model hash hoặc các trường tương ứng
  trong markup/controller output. Browser tìm các nhãn đó trả 0 matches.
- Mobile width/scrollWidth cùng 375px, label font **67.2px**, không overflow.
  Đã reset viewport về mặc định.
- Long-text case vẫn hiện cảnh báo **256 / 1243 tokens** và phạm vi chỉ phần đầu;
  details vẫn đóng mặc định.
- Clear xóa input/preview, ẩn kết quả và disable submit. Không console error/warning.
- Server preview đã dừng; xác minh port8000 đóng. `verification.json` kiểm tra
  lại counts/metrics RAID từ scores, model/rule/runtime/API/client không đổi,
  lưu dấu vết source UI và test logs nội bộ. Không hiển thị metadata đó trên web.

**Kết luận:** hoàn tất sửa cách trình bày trong phạm vi yêu cầu. Không phát hiện
blocker UI correctness qua các checks này; không tuyên bố detector đã cải thiện
performance hoặc đạt yêu cầu sử dụng thực tế trên RAID.

Evidence của evaluation và lượt UI: `AI-text-detector/outputs/runs/raid-clean-frozen-20261213/`.
Không hiển thị record IDs hoặc hashes trong báo cáo tóm tắt cho người dùng.
