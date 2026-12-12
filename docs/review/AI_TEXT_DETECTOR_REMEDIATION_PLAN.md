# AI Text Detector — Implementation Plan

> **For agentic workers:** Khi được cấp quyền implementation, dùng superpowers:subagent-driven-development hoặc superpowers:executing-plans để thực hiện từng task. Chưa chọn execution method. Các checkbox task dưới đây chưa thực hiện.

**Goal:** Hoàn thiện correctness, reproducibility và experiment protocol trong phạm vi bài toán/use case đã chốt.
**Architecture:** Một data/split contract và một scoring path dùng chung. Training chỉ chọn model bằng validation; calibration chọn threshold; final evaluation/inference áp dụng artifacts đã đóng băng. DANN là optional sau core pipeline.
**Tech Stack:** Python, PyTorch, Transformers/PEFT, scikit-learn; JSON configs/manifests; unittest. Không thêm orchestration framework; W&B optional.
**Spec:** Yêu cầu người dùng trong chat và [audit](AI_TEXT_DETECTOR_TECHNICAL_RESEARCH_AUDIT.md), Findings F01–F12. Không coi mọi hướng nghiên cứu trong audit là implementation scope.

Ngày cập nhật: 2026-12-12. Source đối chiếu: main / 9cb19f6fd217e7be6329cdb5278c93d088b6ef6b. Skill: Superpowers 7.0.2, writing-plans bản local. **Chỉ sửa plan; code/tests/experiments chưa triển khai.** Giữ đường dẫn plan hiện có.

## Bạn hiểu tôi muốn gì

Pipeline data → training → evaluation → inference đúng, dễ bảo trì, cấu hình rõ, kết quả truy xuất về code/data/config/checkpoint. Runtime cũ đã mất: không yêu cầu khôi phục, không dùng PNG/CSV lịch sử như verified metrics; không mở lại bài toán hoặc pivot.

## Global Constraints

- Lượt này chỉ sửa file kế hoạch; không sửa source, cài dependencies, tải data/model, training, commit/push.
- Commands/tests/commits trong tasks là đề xuất cho implementation sau này, không phải execution evidence.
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
- [ ] Prepare environment khi implementation được phép: Python 3.11 là target đề xuất, kiểm interpreter sẵn có rồi tạo .venv, không thay system Python. Minimal core: torch, transformers, peft, numpy, pandas, scikit-learn; optional Groq/NLTK/LightGBM/Optuna/W&B tách riêng. Import smoke rồi freeze versions tương thích; không bịa pins. Hoàn thành trước T3.
- [ ] RED: test_invalid_config_fails_before_model_load và test_run_collision_and_provenance. Assert batch/accum<=0, invalid roles/ratios/budget fail; overrides được lưu; collision không overwrite; không gọi model/network.
- [ ] Run RED: .venv/Scripts/python.exe -B -m unittest tests.test_config_artifacts -v → FAIL vì thiếu API/behavior, không coi missing dependency là feature RED.
- [ ] Implement interfaces; precedence defaults→JSON→explicit CLI overrides. Ghi commit, dirty/diff identity gồm implementation files untracked, resolved config/environment và data identity; không secrets/raw text trong logs.
- [ ] Run GREEN: cùng command → PASS; strict JSON đọc lại được, output đúng root.
- [ ] Commit dự kiến: chore: establish validated config and run identity. Chỉ stage task files; không commit trong lượt sửa plan.

### Task 2 — T2 — Data và split isolation (depends T1)

**Files:** Create src/data.py, tests/test_data.py; modify src/dataset.py, notebooks/eda.py, notebooks/data_augmentation.py.
**Interfaces:** prepare_data(inputs: dict[str, Path], cfg: PipelineConfig) -> PreparedData; get_split(data: PreparedData, role: str) -> tuple[Record, ...]. Datasets nhận records/tokenizer, không đọc CFG hoặc tự split.
- [ ] RED: test_duplicate_conflict_and_role_overlap; test_unlabeled_predict_and_adaptation; test_prepare_is_deterministic. Assert duplicate ID/conflicting labels fail hoặc quarantine có reason; same group không vượt roles; label=None chỉ hợp lệ predict/adaptation; cùng inputs/config cho cùng hashes và raw files không đổi.
- [ ] Run RED: .venv/Scripts/python.exe -B -m unittest tests.test_data -v → feature FAIL.
- [ ] Implement recipe label-independent, giữ original IDs/raw hashes, rejection counts. Union original document/prompt groups và normalized exact duplicates; near-duplicate candidates có quyết định/manifest, không giả định exact hashing chứng minh semantic independence. Official test giữ nguyên, overlap development loại/quarantine có audit trail. Development ratios explicit; không undersample calibration/final để balance.
- [ ] Run GREEN: cùng command → PASS; manifest có raw/processed/recipe/split hashes, counts/source/license/version nếu biết; thiếu provenance phải ghi exploratory, không bịa group IDs gốc.
- [ ] Commit dự kiến: fix: preserve data lineage and isolate split roles.

### Task 3 — T3 — Model factory và full-state restore (depends T1–T2)

**Files:** Modify src/model.py; extend src/artifacts.py; create tests/fixtures.py, tests/test_model.py.
**Interfaces:** build_detector(cfg: PipelineConfig, backbone_config: dict, initial_weights: Path | None) -> torch.nn.Module; describe_model(model: torch.nn.Module) -> dict. Không from_pretrained trong constructor; pretrained acquisition là bước explicit ngoài offline tests.
- [ ] RED: test_lora_freezing_and_head_gradients, test_full_state_round_trip, test_disabled_dann_has_no_domain_head. Tiny RoBERTaConfig với actual Transformers/PEFT và random local weights: base frozen đúng mode, adapters/outer head nhận gradient; eval logits sau restore khớp CPU FP32 atol=1e-6, rtol=1e-5; disabled DANN không tạo nhánh thừa.
- [ ] Run RED: .venv/Scripts/python.exe -B -m unittest tests.test_model -v → feature FAIL; fixtures chặn network/download.
- [ ] Implement giữ CLS/head/masks/truncation/dynamic padding; LoRA modules/rank/alpha/dropout configurable. Save architecture config + outer head/LoRA config + full outer state; strict load expected names/shapes. modules_to_save của encoder không thay cho lưu outer heads.
- [ ] Run GREEN: cùng command → PASS; count total/trainable/optimizer parameters được log, không claim hiệu quả LoRA so full fine-tuning.
- [ ] Commit dự kiến: fix: make detector construction and restore explicit.

### Task 4 — T4 — Updates, checkpoint và epoch resume (depends T1–T3)

**Files:** Modify src/train.py; extend src/artifacts.py; create tests/test_training.py.
**Interfaces:** fit(model: torch.nn.Module, data: PreparedData, cfg: PipelineConfig, run_dir: Path, resume_from: Path | None = None) -> TrainingResult; restore_training(path: Path, model: torch.nn.Module, expected_identity: dict) -> dict.
- [ ] RED: test_remainder_matches_reference dùng 5 microbatches/accum=2 → 3 updates, batch cuối nhỏ, gradients khớp sample-mean reference không dropout; test_scheduler_skips_failed_update mô phỏng scaler skip. test_epoch_resume_matches_uninterrupted có dropout/shuffle/early stopping, CPU num_workers=0, tolerance T3; test_first_valid_epoch_saved_and_invalid_loss_rejected.
- [ ] Run RED: .venv/Scripts/python.exe -B -m unittest tests.test_training -v → feature FAIL.
- [ ] Implement accumulation theo actual source sample count/window; flush remainder, ceil planned updates, scheduler theo successful optimizer updates. Sample-weighted losses; NaN/empty loader fail. Best theo validation macro-F1 tại .5, tie giữ epoch sớm hơn; first valid epoch luôn lưu. CPU FP32; CUDA precision explicit/auto-resolved và ghi lựa chọn, scaler chỉ khi cần.
- [ ] Implement resume: last đồng bộ model/optimizer/scheduler/scaler, epoch/global_step, Python/NumPy/Torch CPU/CUDA RNG, sampler generators, best metric/epoch/patience counter và best-checkpoint identity. Atomic last save trước restore best; không ghép best weights với last optimizer. Chỉ resume epoch boundary cùng config/data/environment, mismatch phải fail.
- [ ] Run GREEN: cùng command → PASS; fit không mở calibration/final test để scoring; không cam kết exact replay với random worker transforms không kiểm soát.
- [ ] Commit dự kiến: fix: align optimizer scheduling and resumable checkpoints.

### Task 5 — T5 — Calibration rule và evaluation (depends T1–T2)

**Files:** Create src/evaluate.py, tests/test_evaluation.py.
**Interfaces:** choose_threshold(scores: tuple[ScoredRecord, ...], labels: dict[str, int], budget: float, model_hash: str, calibration_hash: str) -> ThresholdArtifact; apply_threshold(scores: tuple[ScoredRecord, ...], artifact: ThresholdArtifact) -> dict[str, int]; evaluate_scores(scores: tuple[ScoredRecord, ...], records: tuple[Record, ...], artifact: ThresholdArtifact) -> MetricReport.
- [ ] RED: test_threshold_ties_and_degenerate_inputs: scores=[.9,.8,.7,.2], labels=[1,0,1,0], budget=0 → threshold=.9, recall=.5, FPR=0; all scores equal/budget<1 → reject_all. Empty/nonfinite/out-of-range scores, missing/duplicate IDs, one-class calibration hoặc budget ngoài [0,1) → ValueError. test_evaluation_never_refits_threshold; one-class evaluation có AUC/AP=null+reason.
- [ ] Run RED: .venv/Scripts/python.exe -B -m unittest tests.test_evaluation -v → feature FAIL.
- [ ] Implement threshold: candidates là distinct scores + reject_all; lọc empirical calibration FPR<=budget, chọn recall cao nhất→FPR thấp nhất→threshold lớn nhất. Nếu best recall=0: reject_all/value=null, ghi không có positive recall. Lưu achieved rates/counts, model/calibration hashes và algorithm version. Không coi calibration FPR là guarantee ngoài mẫu; không chọn model bằng calibration.
- [ ] Implement report: same >= rule; macro/per-class F1, CM, accuracy, score-based ROC-AUC, AP=average_precision_score. Final FPR dùng Wilson95 khi human records là independent units; nếu nhiều records cùng document/group, dùng group-bootstrap làm interval chính và report số records lẫn groups. Bootstrap 1,000 replicates/fixed seed cho subgroup/paired comparisons, đếm undefined replicates; thiếu trustworthy groups ghi hạn chế. Descriptive FPR@95TPR chọn ROC point TPR>=.95 có FPR thấp nhất, report actual TPR; threshold này không trở thành inference artifact.
- [ ] Run GREEN: cùng command → PASS; metrics tái tính từ records, strict JSON null/reasons nhất quán.
- [ ] Commit dự kiến: fix: separate calibration decisions from final metrics.

### Task 6 — T6 — CLI, offline bundle và end-to-end (depends T1–T5)

**Files:** Create src/inference.py, src/pipeline.py, tests/test_pipeline.py; modify cli.py, src/error_analysis.py, src/plots.py, notebooks/*.py.
**Interfaces:** load_bundle(root: Path) -> ModelBundle; score_records(bundle: ModelBundle, records: tuple[Record, ...]) -> tuple[ScoredRecord, ...]; run_train(cfg: PipelineConfig, data: PreparedData, run_dir: Path, resume_from: Path | None = None) -> TrainingResult; main(argv: list[str] | None = None) -> int.
- [ ] RED: test_bundle_loads_offline dùng actual tiny local model/tokenizer: export, bỏ original cache/path, chặn network, reload process mới → scores/predictions khớp tolerance T3. test_bundle_hash_mismatch; test_nontraining_commands_cannot_train; test_imports_and_help_have_no_side_effects; test_pipeline_smoke synthetic prepare→train→calibrate→evaluate→predict, labels bỏ ở predict, IDs đầy đủ/đúng thứ tự.
- [ ] Run RED: .venv/Scripts/python.exe -B -m unittest tests.test_pipeline -v → feature FAIL, không real training/download.
- [ ] Implement commands prepare/train/calibrate/evaluate/predict; deprecated threshold-only báo chuyển command, không fallback train. Train chỉ mở train/validation/adaptation; calibrate chỉ calibration+selected checkpoint; evaluate chỉ frozen assets, không fit. CLI không import ablation; reports dùng scored records/T5, bỏ dummy labels/hardcoded conclusions và dataset names.
- [ ] Implement bundle self-contained: architecture/head/LoRA config + full weights + tokenizer files (encoder backend), preprocessing/max_len + label map + checksums/dependency versions. Model-stage dùng cho scoring/calibration chưa cần threshold; calibrate tạo calibrated-stage mới gắn threshold, không mutate parent model identity. Predict/evaluate yêu cầu calibrated-stage, thiếu hoặc hash lệch phải fail. load_bundle không gọi remote acquisition. protocol.json freeze shortlist/seeds/config/split hashes/algorithm trước final evaluation; reruns ghi event identity, không gọi đó fresh holdout hoặc overwrite kết quả trước.
- [ ] Run GREEN: cùng command, rồi .venv/Scripts/python.exe -B -m unittest discover -s tests -v → PASS. Synthetic pass chưa chứng minh pretrained-backbone performance.
- [ ] Commit dự kiến: refactor: unify offline pipeline commands and inference.

### Task 7 — T7 — Fair baselines và optional DANN (depends T1–T6)

**Files:** Create src/baselines.py, tests/test_experiments.py; modify ablation.py, src/model.py, src/train.py; extend backend branches src/inference.py.
**Interfaces:** fit_baseline(kind: str, records: tuple[Record, ...], cfg: PipelineConfig, run_dir: Path) -> ModelBundle; run_experiments(config_paths: tuple[Path, ...], data: PreparedData) -> tuple[Path, ...]. Dùng shared types T1, scoring T6, metrics T5.
- [ ] RED: test_vectorizer_fits_train_only (holdout-only sentinel không trong vocabulary), test_matched_splits_and_registered_seeds, test_baseline_bundle_round_trip, test_runner_never_selects_on_final_test. Nếu implement DANN: test_grl_gradient_single_lambda và test_equal_source_exposure_with_target_cycle, target label=None/loader ngắn hơn source.
- [ ] Run RED: .venv/Scripts/python.exe -B -m unittest tests.test_experiments -v → feature FAIL.
- [ ] Implement word/char TF-IDF+LR, majority/length diagnostics, frozen-feature control một backbone; same splits/preprocessing/evaluator và registered tuning/seed budget. Sparse bundle có fitted vectorizer/classifier; chỉ load trusted local artifacts. Historical 12-run matrix chỉ tham khảo.
- [ ] DANN conditional: mặc định off; bật thiếu independent adaptation pool phải fail. Source loader quyết định epoch, cycle target độc lập, bỏ dev×15/min-length. Lclass+Ldomain với GRL coefficient λ(t) → encoder domain gradient −λ∇Ld; Ldomain là mean của source-domain CE mean và target-domain CE mean. Ghi exposures/actual updates/extra target cost. Chưa implement thì từ chối enable, không silently dùng nhánh cũ. λ² hiện tại không tự chứng minh objective vô hiệu.
- [ ] Run GREEN: cùng command → PASS; real experiments chưa nằm trong correctness gate.
- [ ] Commit dự kiến: test: establish comparable baseline and adaptation protocols.

### Task 8 — T8 — Reproducibility handoff và experiments mới (depends T1–T7)

**Files:** Modify README.md, requirements-lock.txt; create tests/test_reproducibility.py; tạo configs/experiments/*.json khi data/budget xác định; CI tối thiểu nếu cần.
**Interfaces:** Consumes APIs T1–T7; produces run directories T1, frozen protocol T6, MetricReport T5, không thêm pipeline khác.
- [ ] RED: test_metrics_recompute_from_saved_scores; test_split_manifest_mutation_rejected; test_completed_run_requires_all_artifacts. Saved scores/threshold/labels tái tạo counts/metrics, seeded bootstrap ổn định.
- [ ] Run RED: .venv/Scripts/python.exe -B -m unittest tests.test_reproducibility -v → feature FAIL.
- [ ] Implement README commands/preconditions/offline limits; minimal data/model cards; completion status riêng train/calibrate/evaluate, parent artifact hashes; missing stages không được ghi verified. Lock/environment đã bắt đầu T1. Nếu CI: same offline CPU suite, không data/model downloads; CUDA checks optional có skipped reasons.
- [ ] Run GREEN: cùng command rồi .venv/Scripts/python.exe -B -m unittest discover -s tests -v → PASS trong locked environment.
- [ ] Experiment gate: chỉ real runs khi data rights/identity, split counts, FPR budget, compute cap đã ghi actual config/protocol và có quyền training/download. Không cần runtime cũ; thiếu real data không chặn offline engineering.
- [ ] Commit dự kiến: docs: document reproducible runs and frozen evaluation protocol.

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
Python3.11/unittest là đề xuất engineering, không phải environment đã cài/verified; nếu không khả thi cập nhật T1/lock trước dependent tasks. New files và tests trong plan chưa tồn tại/chưa chạy.

## Self-Review và handoff

- [x] Spec coverage: F01–F12 và checkpoint issue có owner; không đổi use case/đòi runtime cũ.
- [x] Step scan: mỗi task có Files/Interfaces, named tests/assertions, RED→implementation→GREEN và command/expected result.
- [x] Type consistency: shared types/API names định nghĩa trước, tasks sau tái dùng.
- [x] Review Focus: năm failure modes có tests; environment đưa đầu, actual PEFT/offline restore có T3/T6.
- [x] Proportion: mô tả decisions/interfaces/assertions, không chép implementation bodies hoặc thêm hạ tầng không cần.

Checklist trên là self-review tài liệu, **không phải runtime test pass**. Chưa chọn execution method và chưa có quyền implementation trong lượt này. Khi người dùng yêu cầu triển khai, đề xuất native theo dependencies cho core refactor hoặc subagent-driven nếu muốn independent review từng task; không cần quyết định đó để hoàn tất sửa plan.
