# AI Text Detector

**Dự án NLP nghiên cứu và portfolio: phân loại văn bản tiếng Anh thành Human hoặc AI, với pipeline thí nghiệm và web demo chạy local.**

Dự án sử dụng dữ liệu SemEval 2024 Task 8, so sánh baseline truyền thống với RoBERTa/LoRA và nghiên cứu ảnh hưởng của domain–label imbalance. Pipeline tách riêng huấn luyện, chọn checkpoint, chọn threshold và đánh giá cuối; kết quả được gắn với dữ liệu, config và model tương ứng.

> Đây là research demo. Nhãn Human/AI là dự đoán của classifier, không xác thực tác giả hoặc chứng minh gian lận. Score không phải xác suất hay tỷ lệ nội dung do AI viết. Đánh giá ngoài hiện cho thấy model còn hạn chế lớn về generalization.

## Có gì trong dự án?

| Thành phần | Chức năng hiện có |
| --- | --- |
| Data pipeline | Kiểm tra JSONL, gom nhóm tài liệu/prompt, kiểm tra exact/near duplicates theo heuristic, chuẩn bị splits và lưu manifest. |
| Baselines | Majority, length-only, word/character TF-IDF + Logistic Regression, frozen encoder features + Logistic Regression. |
| Encoder classifier | RoBERTa với LoRA hoặc frozen encoder; checkpoint selection trên validation, resume và kiểm tra lineage. |
| Experiments | Đăng ký cấu hình/seeds, so sánh trên cùng splits; hỗ trợ loss weighting theo label × domain. |
| Evaluation | Threshold chọn trên calibration; confusion matrix, FPR, recall, precision, F1, ROC-AUC, average precision và subgroup metrics. |
| Local demo | FastAPI + HTML/CSS/JavaScript, dùng GPU package đã khóa checkpoint và threshold. |

Code còn có GRL/domain head, nhưng **trainer DANN chưa được hỗ trợ**: `use_dann=true` bị từ chối. Không xem các thành phần này là phương pháp adaptation đã được kiểm chứng.

## Trạng thái và kết quả đã ghi nhận

| Hạng mục | Kết quả / phạm vi |
| --- | --- |
| Artifact cho demo | **B-seed44, epoch 2**, chọn bằng validation từ A/B/C với seeds 42/43/44. |
| Validation của artifact được chọn | Macro-F1 tại cutoff 0.5: **0.917507**. Đây là chỉ số dùng để lựa chọn, không phải blind-test performance. |
| Threshold đang dùng | **0.969521701335907**, giữ nguyên từ calibration với empirical FPR budget 5%. |
| RAID clean external probe | **16.000 mẫu**: 8.000 Human + 8.000 AI, 8 domains và 11 AI generators; checkpoint và threshold cố định. |
| Dữ liệu cải thiện P0 | Split đã tạo nhưng **provisional**: policy crowded fingerprints loại quá nhiều mẫu, cần sửa trước khi dùng làm benchmark chính. Chưa training/calibration với split này. |

Kết quả RAID tại threshold cố định:

| Metric | Giá trị |
| --- | ---: |
| FPR trên Human | **46.025%** — 3.682 / 8.000 mẫu Human bị dự đoán AI |
| Recall AI | **65.8375%** — 5.267 / 8.000 mẫu AI được nhận diện |
| Precision AI | 58.8557% |
| Accuracy | 59.9063% |
| Macro-F1 | 59.7647% |
| ROC-AUC | 0.687244 |

RAID probe lấy từ phần **public có nhãn `train_none.csv`**, dùng làm external evaluation cho detector này; không phải official hidden-test score hay thứ hạng cuộc thi. Kiểm tra overlap đã được thực hiện nhưng không chứng minh loại bỏ mọi semantic duplicate hoặc contamination. Không dùng RAID để refit threshold trong lượt này.

Các số trên trích từ [báo cáo RAID](docs/review/RAID_CLEAN_EXTERNAL_EVALUATION.md) và [protocol chọn serving artifact](docs/LOCAL_GPU_INFERENCE.md), không phải kết quả vừa chạy lại khi cập nhật README. Local artifacts gốc không được phân phối cùng repository. Các plots/submissions cũ trong `outputs/` là lịch sử, không dùng để chứng minh performance của pipeline hiện tại.

## Chạy web demo trên máy hiện tại

### Điều kiện cần

- Môi trường Python có **PyTorch CUDA**, Transformers, PEFT và API dependencies tương thích với package.
- Trusted local serving package chứa model, tokenizer, threshold và manifest. Repository **không kèm weights hoặc package**.
- Chạy từ thư mục repository có `serve_api.py`. Web và API dùng cùng origin; không cần Node hay frontend build để chạy app.

Với layout hiện tại trên Windows, mở PowerShell:

```powershell
Set-Location 'C:\Users\ADMIN\Documents\ChatGPT\AI Text Detector\AI-text-detector'
$python = '..\.venv-cuda\Scripts\python.exe'
$package = '.\outputs\runs\local-gpu-inference-stage1-20261213\package'

$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
& $python -B serve_api.py --package $package --port 8000
```

Đợi `Application startup complete`, mở **http://127.0.0.1:8000/**. Dừng bằng `Ctrl+C`. Khi chuyển máy, thay đường dẫn repository, Python và package bằng đường dẫn thực tế.

**Fresh clone chưa đủ để chạy demo.** Cần cung cấp package và môi trường tương thích; không tự tải model khi startup. Package kiểm tra phiên bản dependencies và inference code, nên thay đổi chúng có thể khiến startup bị từ chối. Không sửa manifest để bỏ qua kiểm tra.

### Sử dụng và đọc kết quả

1. Nhập văn bản **tiếng Anh**, tối đa 20.000 ký tự Unicode, rồi chọn **Kiểm tra văn bản**.
2. Kết quả chính là **Human** hoặc **AI**. Score và threshold nằm trong phần chi tiết, đóng mặc định; UI không hiển thị hash hoặc ID.
3. Kiểm tra cảnh báo truncation: model đọc tối đa **256 tokens gồm special tokens**. Văn bản dài hơn chỉ được chấm phần đầu; hệ thống không tự chia đoạn.

Với rule hiện tại, `score >= threshold` trả AI; thấp hơn trả Human. Ví dụ score `0.821` với threshold khoảng `0.970` vẫn trả **Human**. Điều này không chứng minh văn bản do người viết.

Demo không phân loại từng câu, không highlight AI/Human theo đoạn và không có lớp Mix. Ứng dụng không lưu lịch sử văn bản, không ghi request body/prediction vào file và không gọi dịch vụ inference bên ngoài. Nội dung vẫn tồn tại trong bộ nhớ của request/trang khi xử lý.

### API local

| Endpoint | Mục đích |
| --- | --- |
| `GET /` | Giao diện web. |
| `GET /healthz` | Kiểm tra HTTP process còn hoạt động. |
| `GET /readyz` | Kiểm tra model/package sẵn sàng và trạng thái bận. |
| `POST /v1/predict` | Nhận JSON chỉ có `text`; trả score, nhãn, threshold và thông tin truncation. |
| `GET /openapi.json` | API schema; không bật `/docs` hoặc `/redoc`. |

```powershell
$payload = @{ text = 'An English passage to analyze.' } | ConvertTo-Json
Invoke-RestMethod 'http://127.0.0.1:8000/v1/predict' -Method Post -ContentType 'application/json; charset=utf-8' -Body ([System.Text.Encoding]::UTF8.GetBytes($payload))
```

Server chỉ bind `127.0.0.1`, một worker và một inference đang chạy; request prediction khác khi GPU bận nhận 503, không xếp hàng inference. Không mở launcher hiện tại ra LAN/Internet. Xem [API contract](docs/LOCAL_API.md) và [web MVP](docs/LOCAL_WEB_MVP.md).

## Pipeline nghiên cứu

```text
JSONL + config → prepare → train → calibrate → evaluate
                            │          └────→ predict
                            └→ model bundle + frozen threshold → GPU package → API + web
```

Đóng gói GPU không huấn luyện hoặc chọn lại threshold.

| Tập dữ liệu | Vai trò |
| --- | --- |
| `train` | Fit model, TF-IDF vocabulary và loss weights. |
| `validation` | Chọn cấu hình và checkpoint, không chọn threshold vận hành. |
| `calibration` | Chọn threshold cho từng model đã khóa, theo empirical FPR budget. |
| `final_test` | Đánh giá cấu hình/checkpoint/threshold đã khóa; không dùng để điều chỉnh. |

**FPR budget 5%** là giới hạn tỷ lệ Human bị báo AI trên calibration khi chọn threshold. Đây không phải probability calibration và không bảo đảm FPR trên test hoặc dữ liệu mới ≤5%.

### Dữ liệu và cấu hình

Mỗi dòng JSONL có `id` duy nhất, `text` không rỗng và `label` là `0` (Human) hoặc `1` (Machine/AI). Input `predict` bỏ nhãn hoặc đặt `null`. Duy trì `group_id`, `document_id` hoặc `prompt_id` gốc để giữ các mẫu liên quan trong cùng nhóm; thêm `group_namespace` nếu có nhiều hệ ID. Metadata như `source`, `generator`, `license`, `version` phục vụ provenance và subgroup analysis, không làm input classifier.

Ví dụ **minh họa cho một lượt nghiên cứu mới**, không phải config của artifact demo. Lưu thành `config.json` ở repo root sau khi chuẩn bị dữ liệu có quyền sử dụng:

```json
{
  "paths": {
    "development": "data/development.jsonl",
    "final_test": "data/final_test.jsonl"
  },
  "development_ratios": {
    "train": 0.8,
    "validation": 0.1,
    "calibration": 0.1
  },
  "seed": 42,
  "backbone": "roberta-base",
  "training_mode": "lora",
  "precision": "fp32",
  "calibration_fpr_budget": 0.05,
  "output_root": "outputs/runs",
  "run_id": "example"
}
```

Đường dẫn trong config tính từ thư mục chứa config. Có thể dùng `split_ids` thay ratios để giữ assignment đã đăng ký; seed huấn luyện tách khỏi assignment đã lưu. Không dùng ví dụ này để chia lại dữ liệu của thí nghiệm đã chốt.

`prepare` ghi manifest, gom nhóm liên quan, kiểm tra trùng lặp và quarantine. Nếu cấp `final_test` riêng, pipeline giữ thành viên/thứ tự tập này và loại development overlap. Near-duplicate screening là heuristic; không phát hiện trùng không đồng nghĩa đã chứng minh độc lập.

### Năm lệnh chính

Chỉ chạy khi đã có config, dữ liệu và trusted local encoder assets. `$python` là interpreter tương thích đã chọn. Output mới phải chưa tồn tại, trừ thư mục audit evaluation dùng để lưu các sự kiện riêng.

```powershell
& $python -B cli.py prepare --config config.json --output prepared
& $python -B cli.py train --config config.json --prepared prepared --tokenizer assets/tokenizer --backbone-config assets/config.json --initial-weights assets/encoder.pt
& $python -B cli.py calibrate --bundle outputs/runs/example/model --prepared prepared --output calibrated
& $python -B cli.py evaluate --bundle calibrated --prepared prepared --output evaluation-events
& $python -B cli.py predict --bundle calibrated --input new-input.jsonl --output predictions
```

Encoder assets gồm fast tokenizer có thể lưu lại, JSON kiến trúc khớp và raw encoder state dict. `--allow-random-init` dành cho kiểm tra tổng hợp, không thay thế pretrained weights trong so sánh performance. `--resume-from <run>/last.pt` tiếp tục lượt chưa xuất model bundle, với config/data/tokenizer/code/environment phù hợp.

CLI scoring canonical dùng **CPU FP32**; demo dùng package riêng khai báo **CUDA FP32**. Không mặc định scores bằng nhau tuyệt đối giữa thiết bị hoặc batch contexts. Không thay threshold để bù khác biệt số học sau khi nhìn test.

### Baselines và so sánh công bằng

`ablation.py` nhận các config thật, đăng ký trước khi fit và shortlist bằng trung bình validation macro-F1@0.5 trên cùng bộ seeds. `baseline_kind` hỗ trợ `majority`, `length`, `tfidf_word`, `tfidf_char`, `frozen_features_lr`; bỏ trường này để chạy encoder classifier.

```powershell
& $python -B ablation.py --prepared prepared word-seed42.json frozen-seed42.json lora-seed42.json
```

Mỗi config cần `run_id` riêng, cùng split plan, `output_root`, FPR budget và bộ seeds. Config encoder cần khai báo local tokenizer/config/weights. Sau shortlist, calibration và final evaluation là các bước riêng.

Trainer hỗ trợ ba `loss_weighting` policies: `natural`, `domain_label_independent`, `domain_label_balanced`. Chúng đổi trọng số loss **chỉ từ train**, không resample và không đổi validation/calibration. Weighted policies yêu cầu mỗi train domain có cả hai labels. Công thức, kiểm tra marginals và ledger nằm trong [domain-label ablation](docs/review/DOMAIN_LABEL_ABLATION.md).

Experiments đề xuất trong audit/kế hoạch không đồng nghĩa đã chạy. Chỉ công bố metrics khi xác minh được dữ liệu, protocol, code, config và checkpoint gốc; không suy ra kết quả từ việc một tính năng đã có trong source.

## Tests và tái lập

Với môi trường đã có đủ dependencies, chạy từ repo root:

```powershell
$python = '..\.venv-cuda\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
& $python -B -m unittest discover -s tests -v
node --test tests/web_client.test.mjs
```

Tests dùng synthetic data, tiny local models và fake backends để kiểm tra contracts, split boundaries, checkpoint save/restore, calibration, metrics, HTTP lifecycle và UI logic. **Tests pass chứng minh các hành vi được kiểm tra, không chứng minh model có performance tốt.** Node chỉ cần cho JavaScript tests.

- [`requirements.txt`](requirements.txt): core dependencies với lower bounds, không phải môi trường đã khóa.
- [`requirements-lock.txt`](requirements-lock.txt): snapshot môi trường **CPU Windows/CPython 3.14.10** đã kiểm tra; không dùng để ghi đè môi trường CUDA của demo.
- [`requirements-api.txt`](requirements-api.txt): API dependencies bổ sung cho base environment tương thích; không phải standalone environment lock. Xem [hướng dẫn môi trường API](docs/LOCAL_API.md).

Repository không tự thiết lập GPU environment, tải dataset/model hoặc cung cấp `wheelhouse`. Muốn replay performance cần bổ sung inputs có quyền sử dụng và phiên bản môi trường phù hợp.

Training lưu config/manifest, checkpoint tốt nhất và trạng thái resume; calibration gắn threshold với model và split; evaluation lưu scores, rule, metrics và lineage. Có thể kiểm tra bằng `src.pipeline.verify_training_completion`, `src.inference.load_bundle` và `src.error_analysis.verify_evaluation_completion`. Hash xác nhận tính nhất quán của artifact, không xác thực độ tin cậy của nguồn weights hoặc tính độc lập của holdout. Chỉ nạp model/bundle từ nguồn tin cậy.

## Cấu trúc repository

```text
configs/             Config schema và khai báo serving candidates
src/                 Data, model, training, baselines, evaluation, serving, API
tests/               Python regression tests và JavaScript client tests
web/                 Giao diện local, không frontend framework/build step
docs/                Hướng dẫn inference/API/web
docs/review/         Audit, kế hoạch, reviews và báo cáo thí nghiệm
research/            Script/protocol snapshots của RAID và P0
cli.py               prepare / train / calibrate / evaluate / predict
ablation.py          Đăng ký thí nghiệm và chọn shortlist bằng validation
package_serving.py   Đóng gói model + threshold đã chọn
serve_api.py         Khởi động local API và web
```

Dataset mới, checkpoints, serving packages và private run artifacts không nằm trong repository. [`research/`](research/README.md) lưu code snapshots với giới hạn layout/inputs được ghi rõ; không phải benchmark tái lập bằng một lệnh trên fresh clone. Kiểm tra điều kiện sử dụng của từng nguồn dữ liệu trước khi tải hoặc phân phối lại.

## Giới hạn và công việc tiếp theo

- Phạm vi hiện tại là tiếng Anh; chưa tự xác minh ngôn ngữ. Short text, paraphrasing, translation, editing và mixed authorship có thể làm giảm độ tin cậy.
- RAID probe cho thấy domain shift đáng kể. Không dùng calibration budget hoặc một aggregate metric để hứa mức báo nhầm khi triển khai.
- P0 Amazon Instant Video 2014 còn provisional: cần sửa crowded-fingerprint policy và kiểm tra lại leakage/coverage trước khi tạo split mới. Chưa có canonical film mapping; Human labels là proxy từ corpus, không phải xác thực từng tác giả.
- Web phục vụ demo local. Public hosting, authentication, nhiều người dùng đồng thời và production operations chưa được triển khai.

Ưu tiên tiếp theo là sửa policy dữ liệu P0 và chốt benchmark cải thiện trước khi training; giữ artifact demo hiện tại làm mốc đối chiếu. Đây là hướng công việc được ghi nhận, không phải kết quả cải thiện đã đạt.

## Tài liệu liên quan

- [Technical & research audit](docs/review/AI_TEXT_DETECTOR_TECHNICAL_RESEARCH_AUDIT.md) · [Kế hoạch engineering/experiments](docs/review/AI_TEXT_DETECTOR_REMEDIATION_PLAN.md)
- [GPU package và validation selection](docs/LOCAL_GPU_INFERENCE.md) · [API local](docs/LOCAL_API.md) · [Web MVP](docs/LOCAL_WEB_MVP.md)
- [RAID evaluation](docs/review/RAID_CLEAN_EXTERNAL_EVALUATION.md) · [Error analysis](docs/review/RAID_ERROR_ANALYSIS_AND_IMPROVEMENT_PLAN.md)
- [P0 data preparation](docs/review/P0_DATA_PREPARATION_RESULTS.md) · [Crowded-fingerprint policy review](docs/review/P0_CROWDED_FINGERPRINT_POLICY_REVIEW.md)
- [Research snapshots và giới hạn tái lập](research/README.md)
