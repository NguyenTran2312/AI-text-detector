# Review web MVP local — stage 3

Ngày kiểm chứng: **2026-12-13**. **Tự review**, không phải independent review.
Phạm vi: web local dùng API/package hiện có. Không train/recalibrate/chọn lại
model; không mở test để chỉnh; không publish, merge hoặc push.

## Thiết kế đã review

| Thành phần | Kiểm tra và trade-off |
| --- | --- |
| `web/index.html` / CSS | Vietnamese UI, English input scope; editor/results/limitations; semantic label, status/alert, keyboard focus và responsive layout. Buildless, không CDN/dependency frontend. |
| `web/assets/client.mjs` | Giữ nguyên text; đếm Unicode code points; bounded fetch; kiểm tra finite score, labels, inclusive rule, token/truncation consistency và artifact/model/threshold binding với readiness snapshot. |
| `web/assets/app.mjs` | Không double-submit; khóa editor trong request; edit ẩn kết quả cũ; clear; error/offline/busy/timeout; không tự retry. Render bằng textContent, không nội suy HTML từ API. |
| `src/local_api.py` | Static `/`/assets; exact same-origin allow, vẫn chặn Origin khác/null. Không wildcard CORS; giữ loopback/Host allowlist. Thêm CSP self-only/no-store/no-referrer. Prediction schema/core inference giữ nguyên. |
| Score presentation | Chính: 6 decimals, ghi rõ làm tròn. Chi tiết: score gốc, full threshold và IDs. Không hiển thị “% AI”, không tự tính lại threshold, không gọi score là authorship probability. |
| Truncation | Callout nổi bật trên kết quả: processed/input tokens, gồm special tokens; phần còn lại chưa đánh giá. Không highlight text giả vì chưa có token-to-character offsets. |
| Privacy | Không history/storage/cookie/analytics/external asset. Text trong memory của page/request; không tuyên bố quản lý clipboard/history/cache của browser/OS. |

## Những điểm được xử lý trong review

- Cho phép đúng origin của trang hiện tại để browser POST hoạt động, đồng thời
  kiểm tra khác host/port/scheme và Origin null vẫn bị từ chối.
- Không hiển thị result nếu backend đổi model/threshold giữa readiness và
  prediction hoặc response sai contract. Không gửi model/threshold từ frontend.
- Invalidate result khi edit, tránh gắn kết quả cũ cho text mới.
- Timeout chỉ hủy chờ HTTP; thông báo GPU có thể vẫn chạy. Không tự retry vì
  có thể tạo lượt chấm trùng trong khi worker cũ chưa kết thúc.
- Tách score làm tròn để đọc khỏi score gốc dùng quyết định. Nhãn human được
  giải thích là dưới cutoff, không chứng minh authorship.
- Tăng nội dung giải thích/cảnh báo lên 16px; metadata phụ nhỏ hơn. Đã reload
  browser và kiểm tra lại visual/DOM computed fonts trên bản CSS cuối.

## Tests tự động

- Focused Python API/web: **17 tests pass**, gồm **5 web tests mới**.
- Node built-in test runner: **10 tests pass**, không thêm package npm.
- Full regression lần đầu: 117 tests, một lỗi `test_bundle_loads_offline` vì
  subprocess CLI hết timeout 45 giây khi suite chạy song song với preview GPU.
  Chưa coi đây là lỗi correctness hoặc xác nhận được nguyên nhân chỉ từ một lần.
  Đã dừng server, xác minh port đóng và chạy lại suite riêng, giữ nguyên timeout.
- Full-suite chạy lại riêng: **117 tests pass**, **144.786 giây**, không skips.
  Test CLI cũ pass với timeout giữ nguyên. Kết quả phù hợp với khả năng resource
  contention ở lượt trước, nhưng chưa profile để khẳng định nguyên nhân chính xác.

Logs giữ riêng `tests-full.log`, `tests-full-r2.log`, `tests-web-client.log`.

## Browser QA thực tế

Trên in-app browser, bằng **model GPU thật**, không fake backend:

- Home/readiness, nhập và submit: quan sát pending khóa editor/nút.
- Synthetic short text: score gốc **0.9905120730400085**, 30/30 tokens,
  threshold **0.969521701335907**; label machine. Mở trace thấy đúng artifact/model IDs.
- Synthetic long text 6.660 chars: score gốc **0.9986988306045532**;
  callout **256/1.218 tokens**, phần còn lại chưa được chấm. Đây là kiểm tra UI,
  không phải mẫu có ground-truth để đánh giá detector accuracy.
- Edit text làm ẩn kết quả cũ; clear làm rỗng editor/result và disable submit.
- Mobile breakpoint: DOM width/scrollWidth cùng 375px, layout một cột;
  không horizontal overflow. Đã reset viewport về mặc định.
- Tab từ editor rỗng đi tới nút kiểm tra kết nối, bỏ qua nút đang disabled;
  labels/status/alert có trong accessibility tree. Chưa full screen-reader audit.
- Không thấy console error/warning ở lần kiểm tra. Browser QA không bao phủ
  trực quan mọi lỗi offline/busy; các nhánh đó được kiểm bằng transport/API tests.
- Sau chỉnh CSS: reload app, chạy lại synthetic long text và xác nhận cùng score,
  truncation **256/1.218**. Computed font của callout/limitations **16px**; mobile
  width/scrollWidth vẫn cùng 375px. Reset viewport, clear input/result và kiểm tra
  console lần cuối: không error/warning.

## Client → HTTP → GPU

Client module frontend thực tế được Node gọi qua loopback HTTP với Origin của
trang, dùng **16 mẫu** validation/calibration (8/role, gần cutoff/ngắn/dài trong
giới hạn text). Freeze/hash/data/model bindings được kiểm tra trước so sánh.

- **0 decision mismatches**, max absolute score delta **1.9669532775878906e-6**
  với saved GPU scores. 9/16 requests có truncation metadata.
- Threshold giữ nguyên **0.969521701335907**; source/package checkpoint và
  threshold giữ nguyên SHA-256. Không mở shard test, không refit.
- Static routes trả 200 và CSP/no-store. Evidence lượt đầu:
  `web_client_smoke.json`, trước revision CSS tăng cỡ chữ cuối.
- **Bản cuối** chạy lại actual client→HTTP→GPU: **16 requests pass**, max delta
  **1.9669532775878906e-6**, 0 decision mismatches. Ghi riêng
  `web_client_smoke_r2.json`, `verify_web_client_r2.py`, `web-client-smoke-r2.log`;
  giữ nguyên evidence lượt trước.
- `final_checks.json` xác nhận fingerprints source web/API khớp live smoke bản
  cuối, core inference/dependencies khớp sealed package, liên kết hashes của
  test/smoke logs và port 8000 đã đóng sau khi dừng server preview.

Artifact giữ nguyên:
`aaae8af7c732686a35cf1b099f5d5de5ff1d0b7b364b05d8ae9f1e2f9f5b9750`.

## Giới hạn và kết luận

**Stage3 hoàn thành trong phạm vi local MVP.** Sau tự review, tests và kiểm chứng
bản cuối chưa phát hiện blocker correctness. Server preview đã dừng; dùng lệnh
trong hướng dẫn để chạy lại và mở trang. Không để service chạy nền.

Các checks xác nhận correctness/consistency, không chứng minh FPR thực tế ≤5%
hoặc generalization. English-only chưa có language identification; short text,
editing/translation/mixed authorship vẫn có thể làm detector không đáng tin.
Không dùng score làm bằng chứng duy nhất cho quyết định academic integrity.

Local-only: chưa auth/public deployment/distributed quota. Không thêm các phần
đó trong MVP này. Không mô phỏng việc deploy bằng localhost preview.

Hướng dẫn: [LOCAL_WEB_MVP.md](../LOCAL_WEB_MVP.md).
Evidence workspace: `AI-text-detector/outputs/runs/local-web-mvp-stage3-20261213/`.
