# AI Text Detector — Implementation Plan

> Các mục T1–T8 ghi yêu cầu kỹ thuật và các bước đã thực hiện. Phần nhật ký cuối tài liệu ghi bằng chứng và trạng thái review.

**Goal:** Hoàn thiện correctness, reproducibility và experiment protocol trong phạm vi bài toán/use case đã chốt.
**Architecture:** Một data/split contract và một scoring path dùng chung. Training chỉ chọn model bằng validation; calibration chọn threshold; final evaluation/inference áp dụng artifacts đã đóng băng. DANN là optional sau core pipeline.
**Tech Stack:** Python, PyTorch, Transformers/PEFT, scikit-learn; JSON configs/manifests; unittest. Không thêm orchestration framework; W&B optional.
**Spec:** Yêu cầu người dùng trong chat và [audit](AI_TEXT_DETECTOR_TECHNICAL_RESEARCH_AUDIT.md), Findings F01–F12. Không coi mọi hướng nghiên cứu trong audit là implementation scope.

Ngày cập nhật: 2026-12-12. Source đối chiếu: main / 9cb19f6fd217e7be6329cdb5278c93d088b6ef6b. Kế hoạch gốc được lập với Superpowers 7.0.2. Phần triển khai kỹ thuật đã chạy offline với dữ liệu tổng hợp. Thực nghiệm dữ liệu thực đang chờ đầu vào và phê duyệt.

## Bạn hiểu tôi muốn gì

Pipeline data → training → evaluation → inference đúng, dễ bảo trì, cấu hình rõ, kết quả truy xuất về code/data/config/checkpoint. Runtime cũ đã mất: không yêu cầu khôi phục, không dùng PNG/CSV lịch sử như verified metrics; không mở lại bài toán hoặc pivot.

## Global Constraints

- Triển khai nguồn, test tổng hợp và commit cục bộ trên worktree riêng đã được phép. Tải dữ liệu/model, huấn luyện dữ liệu thực, API trả phí và push/merge cần quyền riêng.
- Các lệnh trong từng task là tiêu chí kiểm tra. Kết quả thực tế nằm trong nhật ký triển khai.
- Human=0, Machine=1; metadata nguồn/generator không trở thành model text input.
- Không chọn model/hyperparameters/seed/threshold từ final test. Test cũ đã ảnh hưởng lựa chọn là exploratory.
- Imports không ghi files/download/install; optional dependencies không chặn CLI help/core imports.
- Giữ audit/historical outputs; new run root riêng, collision mặc định báo lỗi.
- Core experiments dùng một backbone RoBERTa-base; không mặc định chạy lại 12 configs.
- Correctness pass không chứng minh performance; không hứa runtime/VRAM hoặc exact replay qua hardware khác.

## Review Focus

| Failure mode | Task / test bắt buộc |
|---|---|
| ID/label conflict hoặc một document vượt split roles | T2 / test_duplicate_conflict_and_role_overlap |
| Batch dư/AMP skipped update làm lệch gradient và scheduler | T4 / test_remainder_matches_reference, test_scheduler_skips_failed_update |
| Resume mất RNG/early-stopping state hoặc trộn best model với last optimizer | T4 / test_epoch_resume_matches_uninterrupted |
| Calibration ties, thiếu lớp, scores giống nhau | T5 / test_threshold_ties_and_degenerate_inputs |
| Bundle phụ thuộc cache/network hoặc model/threshold không khớp | T6 / test_bundle_loads_offline, test_bundle_hash_mismatch |

## Bạn định làm gì

Ba nhóm: **T1–T2: môi trường/data/provenance → T3–T6: correctness/pipeline → T7–T8: experiments/bàn giao.** DANN có gate riêng, không chặn core.

### File map và shared types

| Files | Trách nhiệm |
|---|---|
| configs/config.py; src/contracts.py (mới) | Config validation và shared dataclasses, không model acquisition |
| src/data.py (mới); src/dataset.py | Validation/preprocessing/splits; tokenization/collation không tự split lại |
| src/model.py; src/train.py | Model factory, training/validation và optional DANN |
| src/artifacts.py (mới) | Identity/manifests, atomic checkpoints, bundle integrity |
| src/evaluate.py; src/inference.py (mới) | Metrics/calibration và label-free scoring |
| src/pipeline.py (mới); cli.py | Orchestration và dispatch; CLI không import ablation runner |
| src/baselines.py (mới); ablation.py | Sparse baselines và registered experiments dùng pipeline chung |
| src/plots.py; src/error_analysis.py; notebooks/*.py | Reports đọc prediction records; notebooks chỉ exploratory wrappers |
| tests/test_*.py; tests/fixtures.py | Offline unit/integration tests, không pretrained downloads |

T1 định nghĩa và tasks sau dùng đúng các types sau:
- PipelineConfig: paths/role mapping, explicit split IDs hoặc development ratios, seed, backbone/revision/max_len/training_mode, LoRA/head config, optimizer/accumulation/precision/workers, selection_metric, calibration_fpr_budget, output_root. Real-run ratios/budget bắt buộc khai báo.
- Record: id: str, text: str, label: int | None, group_id: str, source: str | None, generator: str | None.
- PreparedData: records: tuple[Record, ...], split_ids: dict[str, tuple[str, ...]], manifest: dict. Roles: train, validation, calibration, final_test, adaptation.
- ScoredRecord: id: str, score: float. MetricReport: metrics/counts/undefined_reasons/subgroups: dict; strict JSON, không NaN/Infinity.
- ThresholdArtifact: mode: "threshold" | "reject_all", value: float | None, budget: float, calibration_hash: str, model_hash: str, achieved_rates: dict. Dương khi score >= value; reject_all trả 0.
- TrainingResult: run_dir: Path, best_checkpoint: Path, last_checkpoint: Path, best_epoch: int, best_metric: float.
- ModelBundle: root: Path, backend: "encoder" | "tfidf_lr" | "diagnostic", manifest: dict. Manifest có stage="model" hoặc "calibrated"; bundle chứa assets thực tế theo backend, không chỉ URLs. Model-stage cho phép scoring để calibration; calibrated-stage bắt buộc threshold đã gắn đúng model.

### Task 1 — T1 — Môi trường, config và run identity

**Files:** Create src/contracts.py, src/artifacts.py, tests/__init__.py, tests/test_config_artifacts.py; modify configs/config.py, requirements.txt, README.md; create requirements-lock.txt sau compatibility smoke.
**Interfaces:** load_config(path: Path, overrides: dict) -> PipelineConfig; create_run(cfg: PipelineConfig, data_manifest: dict) -> Path; write_json_atomic(path: Path, payload: dict) -> None. Config/contracts/artifact identity dùng standard library.
- [x] Prepare environment khi implementation được phép: Python 3.11 là target đề xuất, kiểm interpreter sẵn có rồi tạo .venv, không thay system Python. Minimal core: torch, transformers, peft, numpy, pandas, scikit-learn; optional Groq/NLTK/LightGBM/Optuna/W&B tách riêng. Import smoke rồi freeze versions tương thích; không bịa pins. Hoàn thành trước T3.
- [x] RED: test_invalid_config_fails_before_model_load và test_run_collision_and_provenance. Assert batch/accum<=0, invalid roles/ratios/budget fail; overrides được lưu; collision không overwrite; không gọi model/network.
- [x] Run RED: .venv/Scripts/python.exe -B -m unittest tests.test_config_artifacts -v → FAIL vì thiếu API/behavior, không coi missing dependency là feature RED.
- [x] Implement interfaces; precedence defaults→JSON→explicit CLI overrides. Ghi commit, dirty/diff identity gồm implementation files untracked, resolved config/environment và data identity; không secrets/raw text trong logs.
- [x] Run GREEN: cùng command → PASS; strict JSON đọc lại được, output đúng root.
- [x] Commit dự kiến: chore: establish validated config and run identity.

### Task 2 — T2 — Data và split isolation (depends T1)

**Files:** Create src/data.py, tests/test_data.py; modify src/dataset.py, notebooks/eda.py, notebooks/data_augmentation.py.
**Interfaces:** prepare_data(inputs: dict[str, Path], cfg: PipelineConfig) -> PreparedData; get_split(data: PreparedData, role: str) -> tuple[Record, ...]. Datasets nhận records/tokenizer, không đọc CFG hoặc tự split.
- [x] RED: test_duplicate_conflict_and_role_overlap; test_unlabeled_predict_and_adaptation; test_prepare_is_deterministic. Assert duplicate ID/conflicting labels fail hoặc quarantine có reason; same group không vượt roles; label=None chỉ hợp lệ predict/adaptation; cùng inputs/config cho cùng hashes và raw files không đổi.
- [x] Run RED: .venv/Scripts/python.exe -B -m unittest tests.test_data -v → feature FAIL.
- [x] Implement recipe label-independent, giữ original IDs/raw hashes, rejection counts. Union original document/prompt groups và normalized exact duplicates; near-duplicate candidates có quyết định/manifest, không giả định exact hashing chứng minh semantic independence. Official test giữ nguyên, overlap development loại/quarantine có audit trail. Development ratios explicit; không undersample calibration/final để balance.
- [x] Run GREEN: cùng command → PASS; manifest có raw/processed/recipe/split hashes, counts/source/license/version nếu biết; thiếu provenance phải ghi exploratory, không bịa group IDs gốc.
- [x] Commit dự kiến: fix: preserve data lineage and isolate split roles.

### Task 3 — T3 — Model factory và full-state restore (depends T1–T2)

**Files:** Modify src/model.py; extend src/artifacts.py; create tests/fixtures.py, tests/test_model.py.
**Interfaces:** build_detector(cfg: PipelineConfig, backbone_config: dict, initial_weights: Path | None) -> torch.nn.Module; describe_model(model: torch.nn.Module) -> dict. Không from_pretrained trong constructor; pretrained acquisition là bước explicit ngoài offline tests.
- [x] RED: test_lora_freezing_and_head_gradients, test_full_state_round_trip, test_disabled_dann_has_no_domain_head. Tiny RoBERTaConfig với actual Transformers/PEFT và random local weights: base frozen đúng mode, adapters/outer head nhận gradient; eval logits sau restore khớp CPU FP32 atol=1e-6, rtol=1e-5; disabled DANN không tạo nhánh thừa.
- [x] Run RED: .venv/Scripts/python.exe -B -m unittest tests.test_model -v → feature FAIL; fixtures chặn network/download.
- [x] Implement giữ CLS/head/masks/truncation/dynamic padding; LoRA modules/rank/alpha/dropout configurable. Save architecture config + outer head/LoRA config + full outer state; strict load expected names/shapes. modules_to_save của encoder không thay cho lưu outer heads.
- [x] Run GREEN: cùng command → PASS; count total/trainable/optimizer parameters được log, không claim hiệu quả LoRA so full fine-tuning.
- [x] Commit dự kiến: fix: make detector construction and restore explicit.

### Task 4 — T4 — Updates, checkpoint và epoch resume (depends T1–T3)

**Files:** Modify src/train.py; extend src/artifacts.py; create tests/test_training.py.
**Interfaces:** fit(model: torch.nn.Module, data: PreparedData, cfg: PipelineConfig, run_dir: Path, resume_from: Path | None = None) -> TrainingResult; restore_training(path: Path, model: torch.nn.Module, expected_identity: dict) -> dict.
- [x] RED: test_remainder_matches_reference dùng 5 microbatches/accum=2 → 3 updates, batch cuối nhỏ, gradients khớp sample-mean reference không dropout; test_scheduler_skips_failed_update mô phỏng scaler skip. test_epoch_resume_matches_uninterrupted có dropout/shuffle/early stopping, CPU num_workers=0, tolerance T3; test_first_valid_epoch_saved_and_invalid_loss_rejected.
- [x] Run RED: .venv/Scripts/python.exe -B -m unittest tests.test_training -v → feature FAIL.
- [x] Implement accumulation theo actual source sample count/window; flush remainder, ceil planned updates, scheduler theo successful optimizer updates. Sample-weighted losses; NaN/empty loader fail. Best theo validation macro-F1 tại .5, tie giữ epoch sớm hơn; first valid epoch luôn lưu. CPU FP32; CUDA precision explicit/auto-resolved và ghi lựa chọn, scaler chỉ khi cần.
- [x] Implement resume: last đồng bộ model/optimizer/scheduler/scaler, epoch/global_step, Python/NumPy/Torch CPU/CUDA RNG, sampler generators, best metric/epoch/patience counter và best-checkpoint identity. Atomic last save trước restore best; không ghép best weights với last optimizer. Chỉ resume epoch boundary cùng config/data/environment, mismatch phải fail.
- [x] Run GREEN: cùng command → PASS; fit không mở calibration/final test để scoring; không cam kết exact replay với random worker transforms không kiểm soát.
- [x] Commit dự kiến: fix: align optimizer scheduling and resumable checkpoints.

### Task 5 — T5 — Calibration rule và evaluation (depends T1–T2)

**Files:** Create src/evaluate.py, tests/test_evaluation.py.
**Interfaces:** choose_threshold(scores: tuple[ScoredRecord, ...], labels: dict[str, int], budget: float, model_hash: str, calibration_hash: str) -> ThresholdArtifact; apply_threshold(scores: tuple[ScoredRecord, ...], artifact: ThresholdArtifact) -> dict[str, int]; evaluate_scores(scores: tuple[ScoredRecord, ...], records: tuple[Record, ...], artifact: ThresholdArtifact) -> MetricReport.
- [x] RED: test_threshold_ties_and_degenerate_inputs: scores=[.9,.8,.7,.2], labels=[1,0,1,0], budget=0 → threshold=.9, recall=.5, FPR=0; all scores equal/budget<1 → reject_all. Empty/nonfinite/out-of-range scores, missing/duplicate IDs, one-class calibration hoặc budget ngoài [0,1) → ValueError. test_evaluation_never_refits_threshold; one-class evaluation có AUC/AP=null+reason.
- [x] Run RED: .venv/Scripts/python.exe -B -m unittest tests.test_evaluation -v → feature FAIL.
- [x] Implement threshold: candidates là distinct scores + reject_all; lọc empirical calibration FPR<=budget, chọn recall cao nhất→FPR thấp nhất→threshold lớn nhất. Nếu best recall=0: reject_all/value=null, ghi không có positive recall. Lưu achieved rates/counts, model/calibration hashes và algorithm version. Không coi calibration FPR là guarantee ngoài mẫu; không chọn model bằng calibration.
- [x] Implement report: same >= rule; macro/per-class F1, CM, accuracy, score-based ROC-AUC, AP=average_precision_score. Final FPR dùng Wilson95 khi human records là independent units; nếu nhiều records cùng document/group, dùng group-bootstrap làm interval chính và report số records lẫn groups. Bootstrap 1,000 replicates/fixed seed cho subgroup/paired comparisons, đếm undefined replicates; thiếu trustworthy groups ghi hạn chế. Descriptive FPR@95TPR chọn ROC point TPR>=.95 có FPR thấp nhất, report actual TPR; threshold này không trở thành inference artifact.
- [x] Run GREEN: cùng command → PASS; metrics tái tính từ records, strict JSON null/reasons nhất quán.
- [x] Commit dự kiến: fix: separate calibration decisions from final metrics.

### Task 6 — T6 — CLI, offline bundle và end-to-end (depends T1–T5)

**Files:** Create src/inference.py, src/pipeline.py, tests/test_pipeline.py; modify cli.py, src/error_analysis.py, src/plots.py, notebooks/*.py.
**Interfaces:** load_bundle(root: Path) -> ModelBundle; score_records(bundle: ModelBundle, records: tuple[Record, ...]) -> tuple[ScoredRecord, ...]; run_train(cfg: PipelineConfig, data: PreparedData, run_dir: Path, resume_from: Path | None = None) -> TrainingResult; main(argv: list[str] | None = None) -> int.
- [x] RED: test_bundle_loads_offline dùng actual tiny local model/tokenizer: export, bỏ original cache/path, chặn network, reload process mới → scores/predictions khớp tolerance T3. test_bundle_hash_mismatch; test_nontraining_commands_cannot_train; test_imports_and_help_have_no_side_effects; test_pipeline_smoke synthetic prepare→train→calibrate→evaluate→predict, labels bỏ ở predict, IDs đầy đủ/đúng thứ tự.
- [x] Run RED: .venv/Scripts/python.exe -B -m unittest tests.test_pipeline -v → feature FAIL, không real training/download.
- [x] Implement commands prepare/train/calibrate/evaluate/predict; deprecated threshold-only báo chuyển command, không fallback train. Train chỉ mở train/validation/adaptation; calibrate chỉ calibration+selected checkpoint; evaluate chỉ frozen assets, không fit. CLI không import ablation; reports dùng scored records/T5, bỏ dummy labels/hardcoded conclusions và dataset names.
- [x] Implement bundle self-contained: architecture/head/LoRA config + full weights + tokenizer files (encoder backend), preprocessing/max_len + label map + checksums/dependency versions. Model-stage dùng cho scoring/calibration chưa cần threshold; calibrate tạo calibrated-stage mới gắn threshold, không mutate parent model identity. Predict/evaluate yêu cầu calibrated-stage, thiếu hoặc hash lệch phải fail. load_bundle không gọi remote acquisition. protocol.json freeze shortlist/seeds/config/split hashes/algorithm trước final evaluation; reruns ghi event identity, không gọi đó fresh holdout hoặc overwrite kết quả trước.
- [x] Run GREEN: cùng command, rồi .venv/Scripts/python.exe -B -m unittest discover -s tests -v → PASS. Synthetic pass chưa chứng minh pretrained-backbone performance.
- [x] Commit dự kiến: refactor: unify offline pipeline commands and inference.

### Task 7 — T7 — Fair baselines và optional DANN (depends T1–T6)

**Files:** Create src/baselines.py, tests/test_experiments.py; modify ablation.py, src/model.py, src/train.py; extend backend branches src/inference.py.
**Interfaces:** fit_baseline(kind: str, records: tuple[Record, ...], cfg: PipelineConfig, run_dir: Path) -> ModelBundle; run_experiments(config_paths: tuple[Path, ...], data: PreparedData) -> tuple[Path, ...]. Dùng shared types T1, scoring T6, metrics T5.
- [x] RED: test_vectorizer_fits_train_only (holdout-only sentinel không trong vocabulary), test_matched_splits_and_registered_seeds, test_baseline_bundle_round_trip, test_runner_never_selects_on_final_test. Nếu implement DANN: test_grl_gradient_single_lambda và test_equal_source_exposure_with_target_cycle, target label=None/loader ngắn hơn source.
- [x] Run RED: .venv/Scripts/python.exe -B -m unittest tests.test_experiments -v → feature FAIL.
- [x] Implement word/char TF-IDF+LR, majority/length diagnostics, frozen-feature control một backbone; same splits/preprocessing/evaluator và registered tuning/seed budget. Sparse bundle có fitted vectorizer/classifier; chỉ load trusted local artifacts. Historical 12-run matrix chỉ tham khảo.
- [x] DANN conditional: mặc định off; bật thiếu independent adaptation pool phải fail. Source loader quyết định epoch, cycle target độc lập, bỏ dev×15/min-length. Lclass+Ldomain với GRL coefficient λ(t) → encoder domain gradient −λ∇Ld; Ldomain là mean của source-domain CE mean và target-domain CE mean. Ghi exposures/actual updates/extra target cost. Chưa implement thì từ chối enable, không silently dùng nhánh cũ. λ² hiện tại không tự chứng minh objective vô hiệu.
- [x] Run GREEN: cùng command → PASS; real experiments chưa nằm trong correctness gate.
- [x] Commit dự kiến: test: establish comparable baseline and adaptation protocols.

### Task 8 — T8 — Reproducibility handoff và experiments mới (depends T1–T7)

**Files:** Modify README.md, requirements-lock.txt; create tests/test_reproducibility.py; tạo configs/experiments/*.json khi data/budget xác định; CI tối thiểu nếu cần.
**Interfaces:** Consumes APIs T1–T7; produces run directories T1, frozen protocol T6, MetricReport T5, không thêm pipeline khác.
- [x] RED: test_metrics_recompute_from_saved_scores; test_split_manifest_mutation_rejected; test_completed_run_requires_all_artifacts. Saved scores/threshold/labels tái tạo counts/metrics, seeded bootstrap ổn định.
- [x] Run RED: .venv/Scripts/python.exe -B -m unittest tests.test_reproducibility -v → feature FAIL.
- [x] Implement README commands/preconditions/offline limits; minimal data/model cards; completion status riêng train/calibrate/evaluate, parent artifact hashes; missing stages không được ghi verified. Lock/environment đã bắt đầu T1. Nếu CI: same offline CPU suite, không data/model downloads; CUDA checks optional có skipped reasons.
- [x] Run GREEN: cùng command rồi .venv/Scripts/python.exe -B -m unittest discover -s tests -v → PASS trong locked environment.
- [ ] Experiment gate: chỉ real runs khi data rights/identity, split counts, FPR budget, compute cap đã ghi actual config/protocol và có quyền training/download. Không cần runtime cũ; thiếu real data không chặn offline engineering.
- [x] Commit dự kiến: docs: document reproducible runs and frozen evaluation protocol.

### Bộ experiments tối thiểu sau correctness

| ID | Cấu hình / controls | Evidence cần lưu |
|---|---|---|
| E0 | Majority + length-only diagnostic, fit train-only | Counts/shortcut summary, không gọi metadata label-proxy là detector |
| E1 | Word/char TF-IDF+LR; C∈{0.1,1,10}, max_features=10,000; word(1,2), char(3,5) | Validation chọn C; vocab/train-ID hashes, bundle/scores; không mặc định bỏ English stopwords |
| E2 | RoBERTa-base: frozen CLS+LR và LoRA classifier; LoRA r8/alpha16/dropout.1, head dropout.3, max_len256 | Frozen encoder eval; LR C grid E1. LoRA LR∈{1e-5,2e-5}, max3 epochs/patience1; validation chọn epoch. Batch/effective batch theo approved hardware config |
| E3 | Screening seed42 bằng validation, rồi comparison tốt nhất E1/E2 trên paired seeds {42,43,44} | Same splits, report all seeds; deterministic sparse fits ghi rõ, không best-seed picking |
| E4 optional | Source-only vs DANN sau T7 checks và valid adaptation pool | Same source exposure/schedule/seeds; report successful updates, stopping epochs và extra target compute |
| E5 | Freeze shortlist/protocol→calibration mỗi checkpoint→independent final test | Fixed-threshold metrics/CIs và subgroup counts; held-out generator/domain chỉ khi metadata/support đủ; không tune từ final results |

Primary validation metric mặc định macro-F1 tại .5 để giảm thay đổi đồng thời; nếu requirement đã chốt khác thì ghi trước runs. Fairness cần same data/splits/preprocessing và công bố tuning budget từng family; không giả compute linear=encoder. Nếu DANN early-stop khác source-only, không gọi total training budget bằng nhau. Frozen control khác head với LoRA là system comparison, không chứng minh riêng LoRA effect so full fine-tuning.
Trì hoãn probability calibration, full fine-tuning, multi-backbone sweep, LightGBM và augmentation/API.

## Tôi sẽ nhận được gì

Engineering deliverable: offline T1–T8 gates, pipeline/CLI chung, validated contracts, consistent checkpoints và self-contained bundles. Experimental deliverable: E0–E3/E5 có manifests/scores/CIs, E4 conditional; negative results vẫn hợp lệ nếu protocol đúng. Không dùng metrics lịch sử làm acceptance target.

Audit coverage: F01/F07→T5/T6; F02/F09→T1/T2; F03/F04→T4/T7; F05→T1/T8; F06→T6; F08→T4; F10→T7; F11→T1/T6/T8; F12→T3/T6; checkpoint best/last bổ sung→T4.

## Điểm chưa chắc và go/no-go

Chưa có local data/original groups/licenses/hash, hardware/time cap và FPR budget. Đây là required real-run inputs, không tự coi lựa chọn đề xuất là yêu cầu đã chốt. Không sửa official test để có tỷ lệ đẹp; thiếu independent holdout chỉ report exploratory.
Môi trường đã kiểm tra là CPython 3.14.10 trên Windows x64 với PyTorch CPU và unittest. Xem lock cho các phiên bản cụ thể.

## Self-Review và handoff

- [x] Spec coverage: F01–F12 và checkpoint issue có owner; không đổi use case/đòi runtime cũ.
- [x] Step scan: mỗi task có Files/Interfaces, named tests/assertions, RED→implementation→GREEN và command/expected result.
- [x] Type consistency: shared types/API names định nghĩa trước, tasks sau tái dùng.
- [x] Review Focus: năm failure modes có tests; environment đưa đầu, actual PEFT/offline restore có T3/T6.
- [x] Proportion: mô tả decisions/interfaces/assertions, không chép implementation bodies hoặc thêm hạ tầng không cần.

Checklist này ghi phạm vi thiết kế. Nhật ký bên dưới ghi kết quả test và review.

## Nhật ký triển khai và review

Triển khai tuần tự trên worktree `codex/detector-pipeline`. Bảng ghi commit gốc và commit sửa theo review. Số test là bằng chứng tại từng mốc.

| Task | Commits | Review và phạm vi đã kiểm tra |
|---|---|---|
| T1 | `f6324dc`, `7f23915` | Đã duyệt. 4 test config/provenance và CLI help. Smoke CPU dùng Transformers/PEFT thật và `pip check` pass. |
| T2 | `163a35e`, `d6b299c` | Đã duyệt. 14 test offline đến mốc T2. Kiểm tra trùng lặp, namespace, role isolation và lineage. |
| T3 | `bf83e8d` | Đã duyệt. 19 test offline đến mốc T3. Restore head, adapters và weights thật của mô hình nhỏ. Metadata kiến trúc được siết thêm ở T6. |
| T4 | `2500f36`, `5fe5eb0` | Đã duyệt. 29 test offline đến mốc T4. Resume CPU qua ranh giới epoch và logic mô phỏng scaler skip. |
| T5 | `c95e5ba` | Đã duyệt. 37 test offline đến mốc T5. Quy tắc threshold, metrics, bootstrap và hỗ trợ lớp/nhóm. |
| T6 | `81f5b15`, `56b397e` | Đã duyệt. 48 test offline đến mốc T6. Năm lệnh, bundle di động, và checkpoint thuộc đúng run. |
| T7 | `9a01707`, `5be3ded` | Đã duyệt. 56 test ở commit đầu, 24 test của các suite bị ảnh hưởng sau sửa. Baseline sparse/frozen, shortlist và protocol đã đăng ký. |
| T8 | `1f45f33`, `d0854e6` | Đã duyệt. Kiểm tra completion theo bước, tái tính báo cáo và xác minh hash cha khi kiểm tra train và evaluate. Đã xử lý các điểm hoãn từ T2/T5/T6/T7 và áp dụng giới hạn 10.000 đặc trưng của E1. Bản sửa pass 35 test liên quan. Kiểm tra độc lập toàn bộ suite tại `d0854e6` pass 71/71 test offline CPU trong 48,109 giây, mã thoát 0. |
| Sửa sau review toàn nhánh | `f45850a` | Đã duyệt cả 4 điểm. Bản sửa ràng buộc split train, audit đánh giá lặp, cấu hình số của encoder và trạng thái T8. Suite offline CPU pass 78/78 test trong 50,491 giây, mã thoát 0. |
| Ràng buộc tokenizer của run | `9f50a39` | Đã duyệt. Fit, export và xác minh hoàn thành kiểm tra cùng fingerprint tokenizer. Hai regression pass; 54 test liên quan và toàn bộ 80/80 test offline CPU pass trên nội dung source cuối, mã thoát 0. |

Các kiểm tra dùng dữ liệu tổng hợp và mô hình nhỏ cục bộ trên Windows x64, CPython 3.14.10 và PyTorch CPU. E0–E3 và E5 vẫn chờ đầu vào được duyệt. E4 còn phụ thuộc trainer DANN và pool adaptation hợp lệ. CUDA và render Matplotlib chưa được kiểm chứng.

### Quyết định triển khai

- Giữ checkout gốc và triển khai trên worktree riêng theo thứ tự phụ thuộc, với review độc lập từng task. Đổi tiền tố tiêu đề Task Tn thành Task n để công cụ xử lý brief đọc được. Baseline ban đầu chỉ có bằng chứng cú pháp và kiểm tra tĩnh.
- Máy chưa có Python 3.11 tương thích để dùng ngay. T1 kiểm tra và khóa môi trường CPython 3.14.10 x64 riêng bằng smoke CPU offline với Torch/Transformers/PEFT, các thư viện khoa học và `pip check`. T1 chuyển import CLI sang lúc thực thi để giữ lệnh help hoạt động khi thiếu phụ thuộc tùy chọn. T6 thay CLI đầy đủ.
- T2 từng chuyển tiếp `batch_size` rõ ràng qua adapter cũ để giữ hành vi. T3 tạm tách bước lấy weights pretrained của caller cũ khỏi model factory. Các đường chuyển tiếp đó được thay trong T7 khi bỏ runner 12 cấu hình. Không thực hiện tải pretrained.
- T4 bổ sung tokenizer rõ ràng qua keyword bắt buộc, nhận tokenizer có thể lưu hoặc có fingerprint hành vi ổn định. Resume kiểm tra code, dữ liệu, môi trường và định danh run sở hữu. Grad scale bằng không hoặc không hữu hạn gây lỗi rõ ràng. T6 yêu cầu metadata kiến trúc hoàn chỉnh khi restore và giữ `fit` độc lập với pipeline managed.
- T5 để mặc định thận trọng đối với ID nhóm suy ra, cho phép `groups_trustworthy` trong API metrics/bootstrap khi đã xác minh nhóm gốc và dùng chung mẫu nhóm cho bootstrap ghép cặp. Báo số mẫu và nhóm, ghi giới hạn provenance khi diễn giải FPR và báo exploratory khi thiếu bằng chứng độc lập.
- T6 dùng tokenizer, JSON kiến trúc và weights cục bộ qua tham số rõ ràng. Random init cần bật tường minh. Resume và export kiểm tra định danh run và initialization. Khi khôi phục bộ phát hiện schema v1, metadata kiến trúc đã chuẩn hóa phải đầy đủ trước khi nạp tensors. Model-stage lưu bộ phát hiện đầy đủ để chấm score cho calibration, calibrated-stage thêm rule đóng băng để áp dụng quyết định. Model hash bao phủ toàn bộ đầu vào chấm điểm. Mỗi bước đọc shard đúng vai trò và kiểm tra định danh split toàn cục qua manifest.
- T7 thêm baseline sparse, diagnostic và frozen-feature vào cùng contract. DANN bị vô hiệu hóa rõ ràng vì trainer và dữ liệu adaptation chưa được xác minh. T8 dùng artifact hiện có và API kiểm tra tương ứng để xác minh hoàn thành riêng ở từng bước. Một bước chỉ được xác minh khi đủ bằng chứng của bước đó.

- Vòng sửa toàn nhánh dùng chung bộ kiểm tra train/validation cho CLI, managed fit và runner đăng ký. Cấu hình phân bổ phải khớp, kể cả khi không khai báo tùy chọn phân bổ. Có thể bỏ đường dẫn và giữ seed huấn luyện độc lập với seed đã phân bổ. Khai báo đường dẫn thì các giá trị phải khớp manifest. `fit` độc lập vẫn dành cho trường hợp không có metadata managed.
- Audit trong cùng thư mục nhận diện các lần đánh giá lại đúng tập theo hash của ID, văn bản và nhãn. Với sự kiện cũ thiếu văn bản, chỉ có thể đối chiếu hash split chính xác. Hash split chính xác vẫn dùng để xác minh protocol và bằng chứng hoàn thành.
- Một ngoại lệ giới hạn cho quy trình một vòng sửa cuối được dùng để xử lý lỗi tokenizer đã xác nhận. Tính nhất quán giữa train và inference nằm trong mục tiêu được duyệt. Chi phí là thêm một lượt sửa và review riêng. Một run có initialization đã ghi phải dùng cùng tokenizer khi fit và export. Bước xác minh hoàn thành cũng kiểm tra fingerprint trong checkpoint. `fit` độc lập không có initialization giữ hợp đồng hiện có.

### Phạm vi đã chốt sau review toàn nhánh

- E0–E3 và E5 cần dữ liệu có danh tính, quyền sử dụng, nhóm gốc, holdout đã xác minh độc lập, ngân sách FPR và giới hạn phần cứng/thời gian. Kết quả offline dùng dữ liệu tổng hợp và chưa cung cấp bằng chứng về hiệu năng thực tế. E4 cần trainer DANN, pool adaptation hợp lệ và đối chiếu mức tiếp xúc dữ liệu nguồn/đích.
- CUDA AMP, tái lập giữa các hệ điều hành/phần cứng và render Matplotlib tùy chọn cần kiểm chứng riêng. Quy trình 12 lượt cũ, runtime cũ và kết quả PNG/CSV lịch sử nằm ngoài tiêu chí nghiệm thu.
- Core giữ một backbone RoBERTa-base. Hoãn multi-backbone sweep, full fine-tuning, probability calibration, LightGBM, augmentation trả phí, thu thập dữ liệu và tải model.
- Phát hiện trùng gần dựa trên heuristic và ID gốc đã chuẩn hóa từ nguồn. Chứng nhận quan hệ ngữ nghĩa hoặc sự tương đương giữa trường nhóm khác loại cần bằng chứng bổ sung. Bootstrap theo nhóm cần bằng chứng lấy mẫu độc lập từ bên ngoài.
- Audit đối chiếu lại đúng tập nội dung trong cùng thư mục. Đối chiếu giữa nhiều thư mục hoặc phát hiện trùng một phần cần phạm vi riêng. Kiểm tra toàn vẹn cục bộ dựa trên hash cha khi có artifact gốc. Xác thực/chữ ký, chứng thực giữa hệ thống, sửa artifact trong khi đọc và artifact thay thế nhất quán nằm ngoài phạm vi.
- Duy trì bundle cũ tương thích cho chấm điểm, CLI calibration một model và kiểm tra hoàn thành riêng train/calibrate/evaluate. Tự động resume toàn bộ thực nghiệm đăng ký, cờ hoàn thành toàn bộ, push/merge và thực nghiệm thật cần công việc hoặc phê duyệt riêng.

### Chốt bàn giao 2026-12-12

T1–T8, review toàn nhánh và các scoped re-review đã hoàn tất; không còn finding Critical/Important mở trong phạm vi đã review. Bộ kiểm tra cuối tại source commit `9f50a39`: `python -B -m unittest discover -s tests -v`, 80/80 test offline CPU trong 56,293 giây, mã thoát 0. Việc cập nhật trạng thái tài liệu sau đó không đổi source hoặc môi trường.

Giữ branch `codex/detector-pipeline`, worktree và nhật ký review cục bộ để kiểm tra lại; chưa merge/push. Checkout gốc được giữ nguyên. Các quyết định và giới hạn ở trên là lựa chọn triển khai, không phải yêu cầu mới của người dùng. Chi phí chính: môi trường khóa theo Windows/Python 3.14 CPU cần xác minh lại trên máy khác; managed config phải khớp allocation; audit chỉ nhận diện đúng cohort trong cùng thư mục; DANN và thí nghiệm thật vẫn có gate riêng.