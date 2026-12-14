# Review stage 1 — local GPU inference

Ngày kiểm chứng: **2026-12-13**. Phạm vi: đóng gói và Python inference adapter;
chưa triển khai API/web. Đây là **tự review**, không phải independent review.

## Quyết định artifact

- Chỉ xếp hạng bằng validation macro-F1 tại threshold cố định 0.5.
- Chọn arm có mean cao nhất qua cùng ba seeds, rồi chọn checkpoint có validation
  macro-F1 cao nhất trong arm đó. Tie-break được cố định trong code/config.
- Mean A: 0.9039625117578465; B: **0.9072818008589711**; C: 0.9040884243513161.
- Chọn **B-seed44, epoch 2**, validation macro-F1 **0.9175068685543231**.
- Dùng nguyên threshold calibration **0.969521701335907**; không recalibrate.
- Không đọc kết quả test để chọn artifact hoặc kiểm chứng adapter lần này.

Chọn một seed để phục vụ demo không thay thế báo cáo nghiên cứu ba seeds. Validation
đã dùng cho model selection nên metric này không phải ước lượng holdout mới.

## Thiết kế đã review

| Thành phần | Quyết định và kiểm tra |
| --- | --- |
| `src/serving_bundle.py` | Kiểm tra đủ matrix, cùng seeds/data/controlled config, validation freeze và checkpoint provenance; tái tính metric từ validation scores. |
| Package exporter | Kiểm tra native training completion, model/calibration binding và threshold freeze; copy nguyên bytes, publish độc quyền, từ chối ghi đè. |
| Package loader | Kiểm tra member/hash/identity, threshold và selection lineage; không cần truy cập thư mục experiment gốc để nạp gói đã xuất. |
| `src/serving.py` | Nạp model/tokenizer một lần; serialize calls; CUDA0 FP32, eval/inference mode, không autocast; dùng token batching cũ và inclusive frozen cutoff. |
| Input/output | Label/source/generator không vào model; trả score/class, token counts, truncation và artifact identity; không ghi text vào log/result. |
| Runtime contract | Inner model bundle giữ nguyên hợp đồng CPU canonical; outer manifest khai báo GPU riêng, pins dependency versions và fingerprints của inference modules. |

Không thêm model, split, threshold fitting hoặc framework serving. Giữ dynamic
padding/batch32 để giảm thay đổi so với benchmark. GPU floating-point differences
theo batch shape vẫn cần kiểm chứng thực tế; không tuyên bố bit-equivalence.

## Tests đã chạy

- Offline regression: **100 tests pass**, 173.219 giây, gồm **11 serving tests mới**.
- Tests mới bao phủ ranking/ties, metric/role bindings, incomplete matrix,
  byte preservation/portability, tampering/collision, CPU fallback/code/dependency
  drift, cached loads, batching/order/truncation, invalid inputs và frozen decisions.
- Fixture là tiny local untrained model; native completion được mock trong fixture
  export. Đây là correctness tests, không chứng minh detector performance.
- Lượt suite đầu lỗi một test cũ vì sandbox không cho tạo `.git/HEAD` trong thư mục
  tạm; có thêm lỗi decode output Windows. Targeted test chạy lại pass; full suite
  chạy lại với quyền tạo Git tạm và `PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8` pass.
- Giữ cả `tests-full.log` và `tests-full-utf8.log` để không che lỗi lần đầu.

## Kiểm chứng GPU thực tế

**PASS trên RTX 3050 6GB Laptop GPU**, bằng môi trường CUDA hiện có, offline.

| Kiểm tra thực thi | Kết quả |
| --- | --- |
| Validation, batching gốc | 2.500 mẫu; max absolute score delta **0**; 0 quyết định khác. |
| Calibration, batching gốc | 2.500 mẫu; max absolute score delta **0**; 0 quyết định khác. |
| 96 request đơn lẻ | Gồm các mẫu gần cutoff, ngắn và dài của cả hai roles; max delta **4.291534423828125e-6**; 0 quyết định khác; token/truncation metadata đúng. |
| Mixed request sizes | 1/3/17/31/32/33/65; tất cả dưới tolerance 1e-5; 0 quyết định khác. |
| Cached resources | Model load **1**, tokenizer load **1** qua toàn bộ quá trình. |
| Frozen state | Source/package weights và threshold giữ nguyên SHA-256 sau inference; model eval, mọi parameter không requires_grad. |
| Data access | Chỉ nạp validation/calibration; không mở shard final test; không refit threshold. |

Golden scores là **GPU scores đã lưu** của đúng checkpoint/split. Đây là GPU-to-GPU
replay; không chứng nhận CPU/GPU bit-equivalence, không thay thế hoặc xóa các cảnh
báo CPU/GPU lịch sử. Single/mixed parity là kết quả trên tập request đã kiểm tra,
không phải bảo đảm cho mọi văn bản hoặc batch shape có thể có.

Định danh package:

```text
selected_id: B-seed44
artifact_id: aaae8af7c732686a35cf1b099f5d5de5ff1d0b7b364b05d8ae9f1e2f9f5b9750
model_hash: d1c157a5b414a63f353c1b5a80f917cfa36e0d626b4d589f75f045594a0d649b
threshold_sha256: f34d3cf4ca6041803f32568ffdddf3f26c05eb4357dfba2fec55f251fe969f71
```

Evidence: `gpu_verification.json`, `gpu-verification.log`,
`verify_gpu_package.py` và `package/{serving,selection,threshold}.json` trong thư
mục stage1 bên dưới. JSON ghi hash script kiểm chứng, code identity, GPU,
dependency/runtime contract, resource load counts và chi tiết mỗi request.

**Kết luận tự review:** chưa phát hiện blocker correctness trong stage1 sau các
checks trên. Đủ chuyển sang thiết kế/triển khai API local ở giai đoạn tiếp theo;
chưa thực hiện bước đó. Không merge hoặc push trong stage1.

## Giới hạn và bước kế tiếp

- Tests và numerical parity chứng minh tính nhất quán của packaging/inference,
  **không chứng minh FPR thực tế ≤5%** hoặc độ tin cậy với arbitrary user text.
- Một request có thể bị truncation theo cửa sổ gốc; API/UI sau này phải hiển thị rõ.
- Chưa có input-size/rate/concurrency limits ở lớp HTTP, privacy policy, health
  endpoint hoặc web UI; các việc đó thuộc giai đoạn tiếp theo.
- Hash bảo đảm consistency, không xác thực artifact từ nguồn không tin cậy.
  Chỉ nạp trusted local artifacts, không nhận model/checkpoint upload của user.
- Critical dependency/code drift yêu cầu xuất và kiểm chứng một package mới;
  checkpoint và threshold nguồn vẫn giữ nguyên.

Hướng dẫn sử dụng: [LOCAL_GPU_INFERENCE.md](../LOCAL_GPU_INFERENCE.md).
Evidence thực thi nằm tại
`AI-text-detector/outputs/runs/local-gpu-inference-stage1-20261213/` trong workspace.
