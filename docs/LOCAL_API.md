# API local GPU — stage 2

Chỉ dùng cho demo local trên máy có CUDA, bằng package stage1 hiện có. Không train,
recalibrate, đổi threshold/checkpoint, chọn lại model hoặc sử dụng test để chỉnh API.
Ở stage2 chưa có web UI. Từ stage3, cùng launcher phục vụ web tại `/`;
xem [hướng dẫn web MVP](LOCAL_WEB_MVP.md). Core inference/package vẫn giữ nguyên.

## Chạy

Dùng `.venv-cuda` đã tương thích với package. `requirements-api.txt` chỉ bổ sung
FastAPI/Uvicorn và hai dependency còn thiếu; không cài lại CPU lock lên CUDA env.
Lượt cài đã kiểm tra resolver và dùng `--no-deps`, giữ nguyên thư viện inference.
Nếu dựng môi trường mới, dựng base CUDA tương thích trước; `--no-deps` không tự
giải quyết mọi dependency. Chạy `python -m pip check` sau cài đặt.

```powershell
# Từ AI-text-detector-domain-label, dùng Python của .venv-cuda
python -B serve_api.py --package ../AI-text-detector/outputs/runs/local-gpu-inference-stage1-20261213/package --port 8000
```

Launcher cố định `127.0.0.1`, một process/worker, không reload, không proxy headers,
không access log, giới hạn 8 concurrent HTTP connections/tasks. Package được xác
minh/nạp trong startup lifespan, không nạp khi import và không nạp lại mỗi request.
Startup lỗi thì server không sẵn sàng; không CPU fallback. Dừng bằng Ctrl+C.
Không chạy thêm worker/process trên cùng GPU; không mở port ra LAN/Internet.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/readyz
$payload = @{ text = 'An English passage to analyze.' } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/v1/predict -Method Post -ContentType 'application/json; charset=utf-8' -Body ([System.Text.Encoding]::UTF8.GetBytes($payload))
```

## Contract

| Endpoint | Nội dung |
| --- | --- |
| `GET /healthz` | Process HTTP sống; không bảo đảm GPU sẵn sàng. |
| `GET /readyz` | Artifact/model IDs, B-seed44, threshold cũ, CUDA FP32, max_len, input limits và busy state; 503 khi không sẵn sàng. |
| `POST /v1/predict` | JSON **chỉ** `{"text":"..."}`; một văn bản/request. |
| `GET /openapi.json` | Machine-readable schema; `/docs`, `/redoc` chưa bật. Web stage3 ở `/`. |

Prediction trả `score`, `prediction` (human=0/machine=1), `label`, threshold/mode,
input/processed token counts, truncation flag, artifact/model IDs, request ID và
warnings. Header `X-Request-ID` khớp JSON ở response thành công. Không trả input
text hoặc đường dẫn checkpoint. Package artifact ID ràng buộc **inference core**;
API wrapper là source code riêng, được ghi provenance trong smoke evidence/review.

- Input: nonblank string ≤20.000 Unicode characters; toàn body ≤128 KiB, kể cả
  chunked body không Content-Length. Giữ nguyên text, không strip/clean/chunk.
- Chỉ nhận `application/json`, không compressed body; sai media type trả 415.
  Sai schema, malformed JSON, extra fields (kể cả threshold/model) trả 422;
  body quá lớn trả 413. Validation errors không echo input.
- Không nhận query parameters tại prediction. Từ stage3 chỉ nhận Browser Origin
  khớp chính xác origin trang/API (scheme/host/port); khác origin trả 403,
  không bật CORS. Chỉ chấp nhận Host localhost/127.0.0.1.
- Tối đa một inference đang chạy; request prediction khác trả 503
  `inference_busy` + `Retry-After: 1`, không xếp hàng inference.
  Uvicorn có thể trả 503 riêng nếu vượt giới hạn kết nối HTTP.
- Inference lỗi trả generic 503 `inference_unavailable`, readiness chuyển 503;
  cần restart để xác minh/nạp lại package. Health vẫn trả 200.
- Client disconnect/cancel không hủy kernel đang chạy hoặc nhả busy slot sớm.
- Response đặt `Cache-Control: no-store`. Không ghi body/prediction vào file/log,
  không database, không bật tracing/metrics hay gọi dịch vụ bên ngoài.

## Diễn giải đúng

Score **không phải xác suất văn bản do AI viết**. Output có warnings về research
demo, English-only scope (không có language detector) và truncation. Văn bản dài
bị cắt theo max_len gốc, không phải toàn bộ văn bản đều được chấm. Không suy ra
FPR thực tế ≤5% hoặc sử dụng làm căn cứ kết luận gian lận.

## Kiểm chứng

```powershell
$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'
$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'
python -B -m unittest tests.test_local_api -v
python -B -m unittest discover -s tests -v
```

HTTP contract/lifecycle tests dùng fake backend; không phải detector performance
experiments. Real smoke chạy actual launcher trên loopback và đối chiếu một tập
validation/calibration với GPU scores đã lưu, kiểm tra threshold/weights hashes,
error responses và output/log privacy. Không chấm lại test hoặc refit ngưỡng.

Thiết kế tham chiếu official documentation, tra cứu 2026-12-13:
[FastAPI lifespan](https://fastapi.tiangolo.com/advanced/lifespan/),
[request body limits](https://fastapi.tiangolo.com/advanced/request-body-limits/),
[Uvicorn settings](https://uvicorn.dev/settings/).
Kết quả thực thi và giới hạn: [review API](review/LOCAL_API_REVIEW.md).
