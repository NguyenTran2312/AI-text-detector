# Web MVP local — stage 3

UI hiện đặt nhãn **Human/AI** làm kết quả chính; score/ngưỡng chỉ trong chi tiết,
không hiển thị hash hoặc ID. Xem [review cập nhật nhãn](review/HUMAN_AI_LABEL_UI_REVIEW.md).

Web dùng nguyên API và package GPU stage1, trên cùng origin. Không thêm frontend
framework, build step, model, preprocessing, training, recalibration hoặc storage.
Không đăng ký hosting/publish; không mở server ra LAN/Internet.

## Chạy

Dùng môi trường CUDA/API đã kiểm chứng, từ `AI-text-detector-domain-label`:

```powershell
python -B serve_api.py --package ../AI-text-detector/outputs/runs/local-gpu-inference-stage1-20261213/package --port 8000
```

Đợi log `Application startup complete`, mở **http://127.0.0.1:8000/**.
Đóng server bằng Ctrl+C khi dùng xong. Không cần Node để chạy app; Node chỉ dùng
cho tests JavaScript. Không mở `index.html` bằng `file://` hoặc chạy frontend ở
port khác. Browser fetch dùng relative URLs `/readyz`, `/v1/predict`.

## Luồng sử dụng

1. Chờ API sẵn sàng; nhập văn bản **tiếng Anh**, tối đa 20.000 Unicode code points.
2. Chọn **Kiểm tra văn bản**. Giữ nguyên text; không tự strip, chunk hoặc dịch.
3. Xem nhãn **Human** hoặc **AI** và phạm vi đọc. Khi cần, mở
   **Xem score & ngưỡng phân loại** để xem số liệu; phần này đóng mặc định.

Không còn đồng hồ score ở kết quả chính. Score gốc và threshold trong chi tiết
giữ đủ giá trị trả về từ API; nhãn vẫn dùng đúng rule backend đã khóa.
**Score không phải xác suất AI-authorship**, và nhãn human không chứng minh tác
giả là người. UI không có threshold slider hoặc quyền chọn model.

Nếu bị truncation, card kết quả hiển thị nổi bật số tokens đã xử lý/đầu vào
(gồm special tokens), cùng thông báo phần còn lại chưa được đánh giá. Không
highlight phần text được đọc vì API chưa trả token-to-character offsets.

Mục **Xem lại văn bản đã gửi** hiển thị text gốc bằng textContent, không đánh dấu
AI/Human từng câu. Không có tỷ lệ Human/Mix/AI: model chỉ có hai lớp và một score
cho cửa sổ văn bản. Preview được xóa khi edit/clear/kết nối lại; không lưu lịch sử.

Khi sửa văn bản, kết quả trước bị ẩn; phải phân tích lại. Trong lúc request đang
chạy, khóa editor/nút gửi để tránh double-submit và gắn nhầm kết quả. Nút Xóa
xóa text/kết quả đang hiển thị. Không localStorage/sessionStorage/cookies/history,
analytics, CDN hoặc external fonts; text tồn tại trong memory của trang/request.
App không quản lý lịch sử/clipboard/cache của chính trình duyệt hay hệ điều hành.

## Error states và scope

- GPU bận: báo request chưa được xếp hàng, yêu cầu chờ rồi thử lại; không tự retry.
- Timeout: tối đa 45 giây chờ prediction, 8 giây chờ readiness. Hủy fetch không
  hủy kernel GPU; thông báo rõ GPU có thể còn chạy. Timeout là giới hạn client,
  không phải GPU deadline hoặc latency SLO.
- API lỗi/offline: giữ input, báo kết nối lại. Nếu artifact/threshold phản hồi
  khác readiness snapshot hoặc response sai contract, không trình bày score.
- Phạm vi hiển thị cố định: English SemEval2024 research/portfolio demo; chưa có
  language detection. Short text/editing/translation/mixed authorship có thể
  làm giảm độ tin cậy. Calibration FPR budget 5% không bảo đảm FPR thực tế ≤5%.
- Không dùng detector làm bằng chứng duy nhất để kết luận gian lận.

## Engineering

| Module | Vai trò |
| --- | --- |
| `web/index.html` | Semantic Vietnamese UI, form, status/alert, result và limitations. |
| `web/assets/styles.css` | Responsive layout, keyboard focus, không external assets. |
| `web/assets/client.mjs` | Input counting, bounded fetch, contract/identity/rule checks, sanitized errors. |
| `web/assets/app.mjs` | UI state, no duplicate submit, invalidate/clear result và text preview khi edit, textContent rendering. |
| `web/assets/presentation.mjs` | Nhãn Human/AI và copy thân thiện; không thay quyết định classifier. |
| `src/local_api.py` | Serve `/`/assets, chỉ nhận Origin khớp chính xác scheme/host/port hiện tại, không mở CORS; CSP/no-store/no-referrer. |

Core inference modules và package bytes không thay đổi. API tăng version lên
1.1.0 vì thêm static routes/same-origin policy; schema prediction giữ nguyên.
Host allowlist và loopback binding vẫn giữ nguyên. Không thêm public deployment,
auth, database hoặc hệ thống storage ngoài phạm vi.

## Tests

```powershell
node --test tests/web_client.test.mjs
python -B -m unittest tests.test_local_api tests.test_web -v
# Toàn suite: cần base CUDA + requirements-api đã có, offline/UTF-8 như stage2
python -B -m unittest discover -s tests -v
```

Browser QA kiểm tra render, nhập/gửi thực tế, score/truncation, edit/clear,
responsive/keyboard và kết nối API local. Tests fake/transport không chứng minh
detector performance. Evidence thực thi: [review stage3](review/LOCAL_WEB_MVP_REVIEW.md).

Đánh giá ngoài thực hiện trước lượt sửa nhãn UI:
[RAID clean 16.000 mẫu](review/RAID_CLEAN_EXTERNAL_EVALUATION.md). Metrics này cho
thấy giới hạn generalization đáng kể; cải thiện UI không làm detector chính xác hơn.

Tham chiếu 2026-12-13: [FastAPI StaticFiles](https://fastapi.tiangolo.com/tutorial/static-files/),
[MDN Fetch API](https://developer.mozilla.org/en-US/docs/Web/API/Fetch_API/Using_Fetch).
