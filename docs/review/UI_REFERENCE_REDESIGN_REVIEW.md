# Review UI theo ảnh tham khảo

Ngày: **2026-12-13**. Phạm vi: thiết kế lại frontend, giữ nguyên API,
client transport/validation, checkpoint và threshold. Đây là **tự review**.

## Thay đổi và lựa chọn

- Bám phong cách ảnh: nền xanh nhạt, card trắng bo tròn, đồng hồ score lớn bên
  trái và bảng tóm tắt bên phải; mobile chuyển thành một cột.
- Rút gọn ngôn ngữ sử dụng: một ô nhập, nút Kiểm tra; kết quả mô tả tín hiệu,
  không kết luận chắc chắn về tác giả. Ngưỡng/model/request IDs nằm trong chi tiết.
- Gauge dùng score thật 0–1, làm tròn 3 chữ số để đọc; chi tiết giữ score gốc.
  Không hiển thị % AI hoặc tỷ lệ Human/Mix/AI, không tạo nhãn Mix, không tô màu
  tác giả từng câu vì model không cung cấp những khả năng đó.
- Ba dòng tóm tắt là tín hiệu, phạm vi đọc và số tokens đã xử lý; không phải
  phân bố xác suất ba lớp. Gauge xanh tím trung tính, không có risk buckets giả.
- Văn bản dài: cảnh báo rõ chỉ đọc phần đầu, với processed/input tokens. Preview
  toàn văn bản gửi được đặt trong details, không ngụ ý toàn bộ bài đã được chấm.
- Preview render bằng textContent; edit/clear/kết nối lại xóa bản sao đó. Không
  persistence, external assets/fonts hoặc dependency frontend mới.
- Tách `presentation.mjs` cho copy/format; không sửa quyết định theo score làm tròn.
  Sau thành công focus heading kết quả, scroll có tôn trọng reduced motion.

## Kiểm chứng thực thi

| Nhóm | Kết quả |
| --- | --- |
| Focused Python | **17 API/web tests pass**, 3.015 giây. Bao gồm static asset mới, same-origin, limits, privacy, cached inference/cancellation/failure behavior. |
| JavaScript | **15 tests pass** (10 transport/contracts hiện có + 5 presentation tests). Kiểm tra gần cutoff: score hiển thị 0.970 vẫn giữ quyết định dưới ngưỡng khi score gốc thấp hơn cutoff; reject_all không xác nhận human authorship. |
| Static | `node --check web/assets/app.mjs`, `git diff --check` pass. |
| Browser/GPU, short synthetic | Score gốc **0.9785056710243225**, UI **0.979**; 25 tokens; scope toàn bộ đầu vào; threshold trong chi tiết **0.969521701335907**. Preview khớp nguyên văn bản gửi. |
| Browser/GPU, long synthetic | Score gốc **0.998815655708313**, UI **0.999**; cảnh báo **256 / 1243 tokens**, scope chỉ phần đầu. |
| Edit/clear | Edit ẩn kết quả và xóa text preview cũ; clear làm rỗng input/preview, ẩn result, disable submit. |
| Responsive | Mobile override 390×844; DOM width/scrollWidth cùng 375px, result board một cột 280px. Reset viewport về mặc định; không horizontal overflow. |
| Console | Không error/warning ở lần kiểm tra cuối. |

Hai synthetic samples chỉ kiểm tra UI/data flow, **không phải evaluation dataset**
và không chứng minh accuracy/FPR/recall mới. Không chạy lại full training suite
vì backend/training không thay đổi; full-suite stage3 trước đó là evidence lịch sử.

## Giới hạn

Không clone nguyên nội dung khoa học trong ảnh mẫu: không có evidence cho
three-way proportions, sentence attribution hoặc calibrated authorship probability.
Giới hạn English-only, truncation, editing/translation/mixed authorship và báo nhầm
vẫn được giải thích trong UI. Không có kết luận production readiness.

Evidence/hash check của lượt này nằm ở
`AI-text-detector/outputs/runs/local-web-ui-reference-20261213/`.
`final_checks.json` xác nhận API, launcher và client transport vẫn khớp hash từ
stage3 trước; core/dependencies khớp sealed package; checkpoint và threshold
nguồn khớp freeze. Ghi hash từng asset UI cuối. Preview server đã dừng, port
8000 đóng; chạy lại lệnh cũ và Ctrl+F5 để xem giao diện mới.

Kết luận: bản UI theo mẫu đã hoàn thành sau focused tests và browser QA;
chưa phát hiện blocker trong phạm vi đã kiểm tra. Không tuyên bố full accessibility
audit hoặc cải thiện detector performance chỉ từ thay đổi frontend.
Không merge/push/publish trong lượt sửa UI.
