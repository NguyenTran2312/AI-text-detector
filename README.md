# AI Text Detector

Pipeline cục bộ nhận văn bản và trả điểm cho lớp Machine. Nhãn quy ước là Human = 0 và Machine = 1. Các bước chuẩn bị dữ liệu, chọn mô hình, chọn ngưỡng và đo trên tập cuối dùng chung hợp đồng dữ liệu và đường chấm điểm.

## Trạng thái công khai — research/portfolio demo

Web MVP chạy local, chỉ hỗ trợ phạm vi tiếng Anh đã nghiên cứu. Nhãn Human/AI là
tín hiệu của classifier, không xác thực tác giả hoặc chứng minh gian lận. Score
không phải xác suất AI-authorship; calibration FPR budget 5% không bảo đảm FPR
ngoài thực tế ≤5%.

| Evidence đã có | Trạng thái / kết quả |
| --- | --- |
| Serving artifact | B-seed44, epoch2; chọn bằng validation, giữ checkpoint/ngưỡng cũ. [Protocol](docs/LOCAL_GPU_INFERENCE.md) |
| RAID clean external probe | 16.000 mẫu, fixed cutoff: **FPR 46,025%, AI recall 65,8375%**. Đây là public labeled split, không phải official hidden-test/leaderboard. [Báo cáo](docs/review/RAID_CLEAN_EXTERNAL_EVALUATION.md) |
| P0 dữ liệu lượt cải thiện | Split reserve đã tạo nhưng **provisional**: crowded-fingerprint policy loại quá nhiều mẫu; thiếu canonical film mapping. Chưa training/calibration bằng split này. [Counts](docs/review/P0_DATA_PREPARATION_RESULTS.md), [policy review](docs/review/P0_CROWDED_FINGERPRINT_POLICY_REVIEW.md) |

Repository công khai source, tests, protocol và báo cáo; **không kèm dataset,
checkpoint, serving package hoặc prediction files của các lượt mới**. Model demo
cần trusted local package tương thích. Các biểu đồ/submissions cũ đã có trong
`outputs/` là lịch sử, không phải evidence cho pipeline hiện tại.

Các script nghiên cứu được lưu ở [research/](research/README.md). Chúng là
snapshots của local runs, có giới hạn về input artifacts và layout, không phải
một fresh-clone one-command benchmark hoặc chứng nhận independent holdout.

## Môi trường và kiểm tra offline

CLI canonical scoring dùng CPU FP32. Các lượt thí nghiệm cục bộ còn dùng CUDA FP32 với artifact/ngưỡng đã khóa; đường GPU và cảnh báo số học phải được phân biệt với hợp đồng CPU. Cần có sẵn môi trường tương thích và các tệp cục bộ trước khi chạy. Replay qua phần cứng khác và render biểu đồ tùy chọn bằng Matplotlib chưa được chứng nhận.

## Gói inference GPU cho demo local

Stage1 bổ sung `package_serving.py`, `src.serving_bundle` và `src.serving.FrozenGpuDetector`.
Artifact được chọn bằng validation, đóng gói cùng threshold cũ và manifest riêng cho
CUDA FP32; model/tokenizer được nạp một lần. Chưa có API/web trong bước này.
Xem [hướng dẫn local GPU inference](docs/LOCAL_GPU_INFERENCE.md) và
[review/verification stage1](docs/review/LOCAL_GPU_INFERENCE_REVIEW.md).

API local stage2 dùng nguyên package đó qua `serve_api.py`, chỉ bind
`127.0.0.1`, một GPU worker; ở stage2 chưa có web UI. Xem
[hướng dẫn API](docs/LOCAL_API.md) và [review API](docs/review/LOCAL_API_REVIEW.md).

Web MVP stage3 chạy tại `http://127.0.0.1:8000/` bằng cùng launcher/package,
hiển thị nổi bật nhãn Human/AI; score/ngưỡng nằm trong phần chi tiết. UI có
cảnh báo truncation và giới hạn của detector, không hiển thị hash/ID.
Xem [hướng dẫn web](docs/LOCAL_WEB_MVP.md) và [review web](docs/review/LOCAL_WEB_MVP_REVIEW.md).

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
& .venv/Scripts/python.exe -B -m unittest discover -s tests -v
```

Suite dùng dữ liệu tổng hợp, tokenizer và mô hình nhỏ cục bộ. Nó kiểm tra lưu/đọc lại mô hình và checkpoint, ranh giới giữa các tập, tính nhất quán của bundle và tái tính báo cáo. Bản khóa ghi phiên bản gói đã kiểm tra. Khi cần tạo môi trường mới offline, dùng CPython 3.14.10 x64 và đặt sẵn toàn bộ wheel tương thích, gồm PyTorch CPU, trong thư mục `wheelhouse`. Lệnh dưới đây giả định `python.exe` trỏ tới interpreter đó.

```powershell
& python.exe -m venv .venv
& .venv/Scripts/python.exe -m pip --disable-pip-version-check install --no-index --find-links .\wheelhouse --only-binary=:all: -r requirements-lock.txt
```

## Thẻ dữ liệu

- Mỗi dòng JSONL dùng `id` duy nhất và `text` khác rỗng. Các tập `train`, `validation`, `calibration` và `final_test` có `label` bằng 0 hoặc 1. Dữ liệu `predict` phải bỏ nhãn hoặc đặt `label: null`. Vai trò `adaptation` có thể chứa văn bản không nhãn.
- Giữ ID tài liệu hoặc prompt gốc qua `group_id`, `document_id` hoặc `prompt_id`. Dùng `group_namespace` để phân biệt các hệ ID. Có thể ghi `source`, `generator`, `license`, `version` để truy xuất nguồn và báo cáo theo nhóm. Bộ chấm điểm chỉ đọc văn bản.
- `prepare` lập manifest cho nguồn, hash, số dòng mỗi tập và các dòng cách ly. Bước này gộp nhóm liên quan bằng ID và so khớp văn bản chính xác hoặc gần trùng theo heuristic. Với `final_test` cung cấp riêng, pipeline giữ thành viên và thứ tự, loại phần dữ liệu phát triển bị chồng lấn, và báo lỗi nếu có dòng final test không hợp lệ. Việc không phát hiện trùng lặp chưa đủ để xác nhận các tập độc lập.
- Lượt chạy thực cần xác nhận quyền sử dụng, nguồn và phiên bản dữ liệu, tài liệu/nhóm gốc, số mẫu theo lớp và nhóm của từng tập, và tính độc lập của final test. Chỉ báo exploratory nếu không xác nhận được holdout độc lập. Calibration cần có cả hai lớp.

## Năm lệnh

Tạo file cấu hình JSON với `paths` theo vai trò hoặc với nguồn gộp `development`, kèm `split_ids` rõ ràng hoặc `development_ratios` cho ba tập phát triển. Khai báo `calibration_fpr_budget` trong khoảng `[0, 1)`. Các đường dẫn tương đối trong config tính từ thư mục của file đó. Các ví dụ dùng một config đã khai báo `output_root` là `runs` và `run_id` là `example`, đặt ở thư mục hiện tại.

```powershell
& .venv/Scripts/python.exe -B cli.py prepare --config config.json --output prepared
& .venv/Scripts/python.exe -B cli.py train --config config.json --prepared prepared --tokenizer assets/tokenizer --backbone-config assets/config.json --initial-weights assets/encoder.pt
& .venv/Scripts/python.exe -B cli.py calibrate --bundle runs/example/model --prepared prepared --output calibrated
& .venv/Scripts/python.exe -B cli.py evaluate --bundle calibrated --prepared prepared --output evaluation-events
& .venv/Scripts/python.exe -B cli.py predict --bundle calibrated --input new-input.jsonl --output predictions
```

`train` đối chiếu dữ liệu train và validation với hash của từng split đã chuẩn bị, kiểm tra hai tập không trùng ID và nhóm, và yêu cầu `split_ids` hoặc `development_ratios` khớp với lần `prepare`. Có thể bỏ `paths` khỏi cấu hình train. Nếu khai báo, toàn bộ đường dẫn phải khớp manifest. Seed huấn luyện độc lập với seed phân bổ đã ghi trong manifest.

`train` dùng tokenizer Transformers nhanh có thể lưu cục bộ, pad token và padding bên phải, kiến trúc JSON có `model_type` và raw state dict của encoder khớp kiến trúc. Dùng `--allow-random-init` thay `--initial-weights` cho thử nghiệm tổng hợp. Khi dừng ở ranh giới epoch trước lúc xuất bundle, dùng `--resume-from <run>/last.pt` thay cờ khởi tạo và giữ nguyên cấu hình, dữ liệu, tokenizer, mã và môi trường của lượt chạy đó.

`calibrate` đọc tập calibration, chọn ngưỡng cho recall cao nhất trong giới hạn FPR thực nghiệm rồi đóng băng ngưỡng. Nếu không có recall dương trong ngân sách, rule `reject_all` trả Human cho mọi score. `evaluate` áp dụng rule lên final test và ghi sự kiện kiểm toán theo UUID. `predict` dùng cùng rule với `--input` hoặc một shard `predict` đã chuẩn bị qua `--prepared`. Các thư mục artifact mới báo lỗi khi trùng đích. Giữ thư mục đánh giá chung để ghi lịch sử đánh giá lặp lại trên cùng tập cuối. `final_cohort_sha256` nhận diện tập qua ID, văn bản và nhãn, độc lập với thứ tự và nhóm suy ra. `final_test_sha256` giữ định danh split chính xác của protocol. Sự kiện cũ thiếu văn bản được đối chiếu theo hash split chính xác.

## Kiểm chứng kết quả theo bước

| Bước | Bằng chứng đã lưu và cách kiểm tra |
| --- | --- |
| Train encoder | Run giữ `run_manifest.json`, checkpoint tốt nhất, `last.pt` và thư mục `model/`. `src.pipeline.verify_training_completion(run_dir)` kiểm tra chúng cùng hash của manifest và các checkpoint. Chỉ có `last.pt` thì có thể đủ điều kiện resume, chưa có bằng chứng đã xuất bundle. |
| Calibrate | `calibrated/manifest.json` có `calibration_completion` gắn với manifest của model cha và split calibration. `src.inference.load_bundle(path)` kiểm tra thành viên và ngưỡng đã ràng buộc với model, protocol và split. Bundle cũ thiếu mục completion vẫn có thể chấm điểm nếu qua kiểm tra tương thích. |
| Evaluate | `evaluation-events/<uuid>/evaluation.json` lưu hash của bundle đã calibration, manifest dữ liệu và split cuối cùng, rule, score, nhãn, nhóm và báo cáo T5. `src.error_analysis.verify_evaluation_completion(path)` kiểm tra bằng chứng và tái tạo `MetricReport` từ file. Để đối chiếu nguồn, so các hash cha đã ghi với artifact và manifest gốc. |
| Predict | `predictions/predictions.json` lưu score và quyết định theo thứ tự ID, không kèm nhãn. |

Sự kiện đánh giá ghi provenance từ manifest và `report_status: exploratory` với lý do `independent_holdout_unverified`. Thông tin nguồn đầy đủ trong manifest chỉ xác nhận mức độ ghi nhận provenance.

Báo cáo dùng ngưỡng đã đóng băng cho confusion matrix, macro-F1, FPR và TPR. ROC-AUC, average precision và `fpr_at_95_tpr` là các chỉ số mô tả xếp hạng. `fpr_at_95_tpr` chỉ dùng điểm ROC quan sát được có TPR ít nhất 95%. Khoảng tin cậy và chỉ số thiếu điều kiện có lý do trong `undefined_reasons`. CLI dùng mặc định thận trọng với ID nhóm suy ra và ghi lý do nếu thiếu bằng chứng để tính khoảng tin cậy. Sau khi xác minh nhóm gốc độc lập, API `evaluate_scores(..., groups_trustworthy=True)` dùng bootstrap với seed cố định khi đủ số nhóm. FPR đo được trên một tập hữu hạn không bảo đảm FPR khi triển khai.

## Thẻ mô hình và thực nghiệm đã đăng ký

- Các phương pháp hiện có gồm majority và length-only để chẩn đoán, word/char TF-IDF + logistic regression, RoBERTa-base frozen CLS + logistic regression, và encoder classifier source-only với `training_mode` là `lora` hoặc `frozen`. TF-IDF học từ train, dùng tối đa 10.000 đặc trưng, word 1–2 gram và char 3–5 gram, không lọc stopword mặc định.
- Dùng bundle và checkpoint cục bộ đáng tin cậy. Hash weights nhận diện các byte đã dùng. Nguồn gốc weights, quyền sử dụng, hiệu năng trên dữ liệu thực và khả năng tổng quát hóa sang domain/generator khác cần bằng chứng riêng.
- `use_dann=true` bị từ chối. Có các thành phần GRL và domain head trong mô hình, còn E4 cần trainer adaptation đã kiểm chứng và pool mục tiêu độc lập.

```powershell
& .venv/Scripts/python.exe -B ablation.py --prepared prepared word-seed42.json frozen-seed42.json lora-seed42.json
```

Ví dụ runner giả định ba config thật có cùng split plan đã chuẩn bị, `output_root`, FPR budget và seed 42. Mỗi phương pháp, biến thể và seed có `run_id` riêng. `baseline_kind` nhận `majority`, `length`, `tfidf_word`, `tfidf_char` hoặc `frozen_features_lr`. Bỏ trường này cho classifier encoder. Dùng `baseline_c` cho logistic regression. Các ứng viên encoder đăng ký cùng RoBERTa-base, revision, `max_len`, tokenizer, JSON kiến trúc và weights cục bộ qua `tokenizer_path`, `backbone_config_path`, `initial_weights_path`.

Runner ghi `registration.json` trước khi fit. Các kết quả validation dùng macro-F1 tại cutoff 0.5. Mỗi biến thể phải có cùng bộ seed. Trong từng phương pháp, biến thể thắng theo trung bình các seed, hòa chọn hash biến thể nhỏ nhất, giữ lại mọi seed của biến thể thắng. Runner xuất bundle độc lập trong `shortlist/`. Chạy riêng `calibrate` và `evaluate` cho từng bundle cần đo.

| Thực nghiệm | Điều kiện và giao thức |
| --- | --- |
| E0 và E1 | Chạy majority/length diagnostics và word/char TF-IDF + LR sau khi chốt dữ liệu. Sàng lọc `C ∈ {0.1, 1, 10}` chỉ trên validation. |
| E2 | So sánh frozen CLS + LR và LoRA classifier với cùng encoder. Frozen CLS dùng grid C của E1. LoRA dùng rank 8, alpha 16, dropout 0.1, head dropout 0.3, `max_len=256`, learning rate 1e-5 hoặc 2e-5, tối đa 3 epoch và patience 1. Chốt batch và ngân sách phần cứng trước khi chạy. |
| E3 | Sàng lọc seed 42 rồi đăng ký các biến thể đã chọn với seed 42, 43 và 44 ghép cặp. Báo cáo đủ seed, cùng split và công bố ngân sách tuning từng phương pháp. |
| E5 | Đóng băng shortlist và protocol, calibration từng checkpoint, rồi đo final test độc lập. Lưu score, metrics, khoảng tin cậy và số lượng theo nhóm. Đánh giá held-out generator/domain khi metadata và số mẫu đủ. |

E0–E3 và E5 trong bảng là protocol đề xuất; không đồng nhất với các local runs
SemEval/RAID đã thực hiện theo cấu hình riêng. Xem [domain-label ablation](docs/review/DOMAIN_LABEL_ABLATION.md),
[serving selection](docs/LOCAL_GPU_INFERENCE.md) và các báo cáo liên kết ở đầu README
để phân biệt capabilities, protocol và executed evidence. Các reports tham chiếu
private local artifacts không có nghĩa các artifacts đó được phân phối cùng repo.
Tạo `configs/experiments/*.json` sau khi chốt nguồn/rights, splits, FPR budget,
weights và compute; không tự dùng các split P0 provisional cho training chính.
[Kế hoạch và nhật ký triển khai](docs/review/AI_TEXT_DETECTOR_REMEDIATION_PLAN.md)
