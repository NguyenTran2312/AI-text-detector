# Review API local — stage 2

Ngày: **2026-12-13**. Phạm vi: API local dùng package stage1; không web UI,
không train lại model, recalibrate, đổi threshold hoặc chọn lại artifact.
Đây là **tự review**, không phải independent review.

## Thiết kế và trade-offs

| Nội dung đã review | Quyết định |
| --- | --- |
| Model lifecycle | `src/local_api.py:create_app` không đọc package khi construct/import; lifespan nạp `FrozenGpuDetector` một lần. Startup fail thì không phục vụ. |
| Inference contract | Không sửa `src/serving.py`, `src/serving_bundle.py` hay native inference modules; dùng nguyên package B-seed44, threshold 0.969521701335907. |
| HTTP input | Chỉ nhận JSON một text; strict string/nonblank/≤20.000 chars; extra fields bị cấm. Giữ nguyên text. Body limit 128 KiB bằng FastAPI, kể cả chunked body. |
| GPU concurrency | Một worker thread, một active inference, không inference queue; busy trả 503/Retry-After. Chọn từ chối sớm thay vì tích request trên GPU 6GB. |
| Cancellation | Shield future; completion callback mới nhả slot. Client hủy không tạo request GPU chồng nhau; late exception được consume. |
| Inference failure | Redact error, fail closed: readiness/prediction 503 đến khi restart; không tự retry/fallback hoặc đổi rule. |
| Local boundary | Launcher chỉ bind 127.0.0.1, một process, không reload/proxy headers/access log. Host allowlist, Origin chưa bật; không CORS/web UI. |
| Privacy | Validation errors không echo input; output không kèm text/path; no-store response; không lưu body/prediction, tracing/metrics hoặc gọi external service. |
| Output | Score/class, threshold/mode, truncation/token counts, artifact/model IDs và request ID. Warnings không diễn giải score thành authorship probability. |
| Dependency | Thêm riêng fastapi0.168.0, uvicorn0.56.0, starlette1.10.0, opentelemetry-api1.46.1 bằng --no-deps sau dry-run; không nâng cấp GPU dependencies. `pip check` pass. |

## Những điểm được xử lý khi tự review

- Request cancel không được nhả GPU slot trước khi worker hoàn thành; giữ future
  ngoài cancellation của request và release bằng completion callback.
- Consume exception của worker đến muộn để không phát sinh unhandled-future log
  có thể lộ chi tiết exception sau khi client disconnect.
- Không dùng validation error response mặc định vì nó có thể echo input.
- Executor submission lỗi chuyển sang trạng thái unavailable, nhả slot và trả
  lỗi generic; không để busy lock kẹt hoặc tiếp tục phục vụ sau lỗi runtime.
- Dùng body limit có sẵn của phiên bản FastAPI đã cài thay vì thêm parser/middleware
  buffering riêng. Không sửa adapter đã được package fingerprint ràng buộc.

## Tests thực thi

- Focused API: **12 tests pass** (1.404 giây).
- Regression: **112 tests pass**, 180.417 giây, offline, UTF-8, không skips.
- Bao phủ cached load/lifespan cleanup/startup failure; strict inputs/privacy;
  byte/chunked body limits; Host/Origin/media/encoding/query policy; frozen rule;
  busy/health responsiveness; cancellation; fail-closed runtime; schema và launcher.
- Tests dùng fake backend cho HTTP/lifecycle. Đây là correctness tests,
  không phải bằng chứng detector accuracy/FPR/recall hoặc load-test vận hành.
- Lượt tra pip trong sandbox bị chặn mạng; tra/cài lại với quyền mạng phù hợp
  thành công. Không có dependency inference nào được thay đổi.

## HTTP/GPU smoke

**PASS**, chạy actual `serve_api.py` qua subprocess, Uvicorn/h11, loopback và GPU
thật bằng nguyên package stage1. Không dùng fake backend trong lượt smoke này.

| Check thực thi | Kết quả |
| --- | --- |
| Frozen package | Artifact `aaae8af7c732686a35cf1b099f5d5de5ff1d0b7b364b05d8ae9f1e2f9f5b9750`; B-seed44; threshold **0.969521701335907**. |
| HTTP prediction | **32 requests**, 16 validation + 16 calibration; gồm gần cutoff/ngắn/dài trong giới hạn input. **0 decision mismatches**, max absolute score delta **1.9669532775878906e-6** với saved GPU scores. |
| Truncation metadata | 20/32 requests bị truncate; kiểm tra processed_tokens và flag khớp max_len gốc. Không thay preprocessing. |
| Provenance | Validation/calibration score file hashes khớp freeze records; data/split/model bindings khớp package. JSON evidence ghi source/API code hashes và dependency versions. |
| Error/privacy | 422/413/415/403 đúng các case đã gửi; request IDs riêng và no-store; không có input text trong prediction/error response hoặc server log đã kiểm tra. |
| Frozen bytes | Source/package checkpoint và threshold giữ nguyên SHA-256 trước/sau. Critical inference dependency versions/code fingerprints khớp sealed package. |
| Scope/cleanup | Không mở shard test, không fit/recalibrate. Server subprocess kiểm thử đã được dừng; không để API chạy nền. |

Smoke chỉ đối chiếu **32 requests**, không đánh giá lại toàn bộ holdout. Trong
2.500 mẫu mỗi role có 2.478 validation và 2.483 calibration text nằm trong giới
hạn 20.000 chars; verifier chọn 16/role từ tập đó để kiểm tra HTTP transport và
numerical parity, không chọn lại model hoặc threshold. Test unit kiểm tra riêng
việc từ chối input vượt giới hạn.

Evidence: `api_smoke.json`, `api-smoke-r2.log`, `server.log`, `tests-full.log`,
`verify_local_api.py` tại thư mục stage2 bên dưới. Script hash, API source hashes,
cached file/split hashes và mỗi request ID/score delta được lưu, không lưu raw text.

Lượt verifier đầu dừng trước khi mở server do giả định nhầm calibration report
có field `evidence` giống validation report. Đã kiểm tra schema thực tế và sửa
verifier theo role, ràng buộc calibration score file với `thresholds_frozen.json`,
threshold và split hash. Không sửa API/checkpoint/threshold vì lỗi verifier này.
Giữ log lỗi ban đầu `api-smoke.log` và log chạy lại riêng `api-smoke-r2.log`.

**Kết luận tự review:** chưa phát hiện blocker correctness sau tests/smoke trên.
API local đủ làm backend cho giai đoạn web tiếp theo trong phạm vi demo đã chốt;
chưa có kết luận production readiness hoặc detector performance mới.

## Giới hạn và bước tiếp theo

- Local-only research/portfolio API, chưa có authentication, distributed rate
  limiting hoặc public hosting. Giới hạn concurrency không phải quota theo user.
- Readiness phản ánh package đã nạp và chưa ghi nhận inference lỗi; không chạy
  GPU heartbeat/kernel trên mỗi health request.
- Không có hard timeout hủy CUDA kernel. Client timeout/disconnect vẫn giữ busy
  slot đến khi worker hoàn tất; lỗi runtime cần restart.
- Parity với saved GPU scores chỉ xác nhận tính nhất quán implementation;
  không chứng minh FPR thực tế ≤5% hoặc phù hợp để kết luận academic misconduct.
- English-only scope chưa có language identification; long text bị truncate
  theo model window gốc. UI tiếp theo phải thể hiện các giới hạn đó.
- Khi làm web cần quyết định same-origin/CORS policy và hành vi busy/error;
  chưa mở Origin hoặc triển khai frontend ở stage2.
- Chưa merge/push. Các thay đổi stage1 hiện có được giữ nguyên.

Hướng dẫn: [LOCAL_API.md](../LOCAL_API.md). Evidence trong workspace:
`AI-text-detector/outputs/runs/local-gpu-api-stage2-20261213/`.
