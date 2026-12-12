# AI Text Detector — Technical Research Audit

Ngày chốt tra cứu: **2026-12-12**, Asia/Saigon. Ngôn ngữ: tiếng Việt; phạm vi: audit và hỗ trợ quyết định, không implementation.

## 1. Executive Summary

**Khuyến nghị: B → C: đơn giản hóa baseline và củng cố dữ liệu/evaluation trước, sau đó nghiên cứu generalization ở false-positive rate thấp.** Giữ detector như một research instrument. Chưa nên đầu tư tiếp vào toàn bộ 12 cấu hình LoRA+DANN, cũng chưa có cơ sở bỏ toàn bộ dự án để chạy theo bài toán khác.

Detection còn có ích trong benchmark/forensics, kiểm tra tập văn bản và sàng lọc có người đánh giá khi biết ngôn ngữ, domain, chính sách AI và có calibration data đại diện. Nó không đủ làm căn cứ duy nhất kết luận gian lận, đánh giá năng lực người viết hoặc xác nhận văn bản bất kỳ là do người viết. AI origin cũng không đồng nghĩa với sai sự thật, spam hay vi phạm chính sách. [Turnitin](https://guides.turnitin.com/hc/en-us/articles/22774058814093-Using-the-AI-Writing-Report) tự giới hạn vai trò của công cụ; bằng chứng benchmark gần đây cho thấy rewrites thực tế khác rất xa clean generations [L3, L4, L6].

Năm vấn đề quyết định: **F01** test-derived threshold và test-based model ranking; **F02** dữ liệu không có lineage đủ để tái lập; **F03** DANN dùng target-dev và adversarial scaling λ²; **F04** ablation bị confound bởi số source updates và nhiều thay đổi đồng thời; **F05** artifacts lịch sử chưa nối được tới code/data/checkpoint hiện tại. Đây là lý do sửa thiết kế nghiên cứu trước khi tăng độ phức tạp.

Confidence cao về các findings đọc trực tiếp từ code; vừa về hướng B→C; thấp về performance thực tế của dự án và commercial adoption. Không có runtime metrics được xác minh trong audit. Local workspace không chứa checkout của GitHub: chỉ có `.git`, branch `master` chưa có commit, không remote. Audit remote được neo tại **9cb19f6fd217e7be6329cdb5278c93d088b6ef6b**, commit time hiển thị **2026-06-10T01:53:32+07:00**. Không suy luận đây là ngày chạy thí nghiệm.

Phương án dự phòng: benchmark/evaluation toolkit cho detector, gồm leakage diagnostics, fixed-threshold evaluation và failure analysis. Chỉ pivot sang workflow evidence nếu có đối tác cung cấp revision/process data và nhu cầu cụ thể. Chưa có dữ liệu đó trong repository.

## 2. Repository Evidence and Current State

### 2.1 Phương pháp và Git context

Đã chạy các lệnh read-only: `Get-Location`, `Get-ChildItem -Force`, `rg --files`, `git status --short`, `git branch --show-current`, `git log -5 --oneline`, `git remote -v`, `git ls-remote`. Local `git log` báo chưa có commit; status trước audit không có changes. Không checkout/clone/fetch/reset/clean, không import project, không chạy CLI/EDA, không cài dependencies. Network shell mặc định bị chặn; đọc public HTTPS với quyền escalation thành công. GitHub API bị rate limit; chuyển sang HTML/raw và `ls-remote`. Không có auto-review rejection.

Đã đọc README, requirements, config, cả 5 module `src`, hai scripts notebooks và hai entry points; đọc các đoạn logic cốt lõi kèm số dòng. Các lần đọc đầu dùng `main`, sau đó cố định SHA để đối chiếu. GitHub landing page hiển thị 92 commits; chỉ xác minh metadata tip và inventory hiện tại, **không tuyên bố đã audit toàn bộ 92 commits hoặc lịch sử diff**. Không thấy AGENTS.md trong local workspace; inventory remote đã truy cập không hiển thị file này.

### 2.2 Evidence index

Mọi ký hiệu E bên dưới trỏ vào cùng commit. Số dòng là số dòng source, không phải số dòng HTML. Những khoảng dòng được ghi trong prose để tra cứu.

| ID | Evidence cố định | Nội dung |
|---|---|---|
| E1 | [README.md](https://github.com/NguyenTran2312/AI-text-detector/blob/9cb19f6fd217e7be6329cdb5278c93d088b6ef6b/README.md#L42) | Claims LoRA/DANN, download links L65–88, 12 runs L192–205, GPU/resume claims L209–261 |
| E2 | [configs/config.py](https://github.com/NguyenTran2312/AI-text-detector/blob/9cb19f6fd217e7be6329cdb5278c93d088b6ef6b/configs/config.py#L7) | Paths, label/domain mapping, max_len, hyperparameters |
| E3 | [src/model.py](https://github.com/NguyenTran2312/AI-text-detector/blob/9cb19f6fd217e7be6329cdb5278c93d088b6ef6b/src/model.py#L10) | GRL L10–26, LoRA L35–53, heads/CLS L55–79, schedule L81–85 |
| E4 | [src/dataset.py](https://github.com/NguyenTran2312/AI-text-detector/blob/9cb19f6fd217e7be6329cdb5278c93d088b6ef6b/src/dataset.py#L18) | Tokenization, collator, split builder L79–112, loaders L115–137 |
| E5 | [src/train.py](https://github.com/NguyenTran2312/AI-text-detector/blob/9cb19f6fd217e7be6329cdb5278c93d088b6ef6b/src/train.py#L57) | Training L57–140, evaluation L143–169, thresholds L172–182, submission L185–204, checkpoints L21–54 |
| E6 | [ablation.py](https://github.com/NguyenTran2312/AI-text-detector/blob/9cb19f6fd217e7be6329cdb5278c93d088b6ef6b/ablation.py#L96) | 12 configs L96–197; run_single L227–408; run_all L415–509; ranking L516–529 |
| E7 | [cli.py](https://github.com/NguyenTran2312/AI-text-detector/blob/9cb19f6fd217e7be6329cdb5278c93d088b6ef6b/cli.py#L76) | Raw loading/split L76–106; threshold-only call L110–120 |
| E8 | [notebooks/eda.py](https://github.com/NguyenTran2312/AI-text-detector/blob/9cb19f6fd217e7be6329cdb5278c93d088b6ef6b/notebooks/eda.py#L298) | Cleaning L298–349, balancing L352–361, baselines L367–439, hardcoded conclusion L574–596, output L624–629 |
| E9 | [notebooks/data_augmentation.py](https://github.com/NguyenTran2312/AI-text-detector/blob/9cb19f6fd217e7be6329cdb5278c93d088b6ef6b/notebooks/data_augmentation.py#L39) | Config L39–55, prompts L121–155, API L215–239, dedup L276–301, cleaning L363–402, main L408–455 |
| E10 | [src/error_analysis.py](https://github.com/NguyenTran2312/AI-text-detector/blob/9cb19f6fd217e7be6329cdb5278c93d088b6ef6b/src/error_analysis.py#L34) | Prediction/default threshold L34–78; plots and source/length breakdown; hardcoded dataset names L201/212 |
| E11 | [outputs/plots](https://github.com/NguyenTran2312/AI-text-detector/tree/9cb19f6fd217e7be6329cdb5278c93d088b6ef6b/outputs/plots) | Historical PNG inventory; no ablation_results.json visible |
| E12 | [outputs/submissions](https://github.com/NguyenTran2312/AI-text-detector/tree/9cb19f6fd217e7be6329cdb5278c93d088b6ef6b/outputs/submissions) | 12 named CSVs; presence ≠ verified metrics |
| E13 | [requirements.txt](https://github.com/NguyenTran2312/AI-text-detector/blob/9cb19f6fd217e7be6329cdb5278c93d088b6ef6b/requirements.txt#L1) | Lower bounds only, including torch/transformers/peft; no sentencepiece listed |
| E14 | [tip commit](https://github.com/NguyenTran2312/AI-text-detector/commit/9cb19f6fd217e7be6329cdb5278c93d088b6ef6b) | Remote identity and timestamp |

### 2.3 Inventory và mức xác minh

| Thành phần | Implemented/configured | Executed evidence | Verified |
|---|---|---|---|
| RoBERTa, DeBERTa-v3, DistilRoBERTa | AutoModel/AutoTokenizer + names trong E6 | Filenames riêng từng backbone | Static support; chưa load weights |
| LoRA | Luôn bật trong run_single, r=8/alpha=16 | Không có parameter logs/checkpoint để đối chiếu | Code có; lợi ích chưa xác minh |
| DANN/GRL | Hai heads, domain loss, schedule | PNG/CSV tên DANN | Gradient algebra kiểm tra tĩnh; chưa autograd test |
| 12 configs | Xác nhận trong list E6 | 12 CSV names | Không xác nhận 12 successful current-code runs |
| TF-IDF+LR/LightGBM | E8 có implementation | Không thấy machine-readable result đi kèm | Không có matched comparison với transformer |
| Error analysis | CM, ROC, PR, source/length plots | Nhiều PNG trong E11 | Inventory; chưa đọc ảnh để chép metrics |
| Data | External Drive + absolute paths | Không có local JSONL | Sizes/license/hash/duplicates chưa xác minh |
| Checkpoints | Helpers save/load implemented | Remote checkpoints chỉ thấy hello.txt | Chưa round-trip/inference |
| Tests/logs | Không thấy tests/CI/run logs ở inventory đã đọc | Không có local artifacts | Chưa kiểm chứng runtime |

`outputs/plots` có ablation_summary.png và roc_curves_all.png. Historical DeBERTa artifacts dùng `run1_deberta_baseline`, `run2_deberta_dann_default`, trong khi current list dùng `run1_deberta_base`, `run2_deberta_dann`. Distil run3 có CSV nhưng không thấy bộ PNG tương ứng. Các khác biệt này là evidence của provenance gap, không chứng minh thí nghiệm giả hay thất bại.

Repository có `Báo_cáo.pdf`; mở raw PDF bằng web thất bại. Python hiện có không có pypdf/pdfplumber/fitz, nên không cài hoặc tạo file trung gian. Chưa đọc nội dung/figures PDF; chưa xác minh các historical claims có thể nằm trong đó. Không tải datasets/checkpoints hay đọc CSV toàn bộ. Maturity: research prototype có modular pipeline và historical outputs, chưa là reproducible benchmark hoặc deployment candidate.

### 2.4 Workflow tái dựng

Raw SubtaskA JSONL (tên file gợi SemEval/M4, chưa xác nhận identity) → EDA cleaning + majority undersampling **hoặc** augmentation từ raw + PeerRead/Groq → cùng tên cleaned_text_data.jsonl → Polars/Pandas → random stratified 80/20 source train/val → dev làm target adaptation và evaluation → per-item tokenization/truncate 256 → dynamic padding → LoRA encoder + class/domain heads → source-val macro-F1 chọn checkpoint → dev/test evaluation → test ROC chọn threshold → unlabeled CSV → error analysis ở argmax/default 0.5.

## 3. Strengths

- E3–E5 tách model, dataset, training; cấu hình tập trung E2 và dataclass E6 giúp việc audit/controlled redesign khả thi.
- GRL backward đảo dấu đúng; class loss dùng source labels, target class labels không được dùng trong loss tại E5 L94–106. Đây là điểm đúng của implementation, không phải bằng chứng adaptation hiệu quả.
- E4 truyền attention_mask, truncate tường minh, dynamic padding; E5 có train/eval mode, no_grad, gradient clearing, clipping và best-checkpoint restore.
- ROC-AUC ở E6 L363 dùng continuous machine probabilities, không dùng hard labels; E8 baseline AUC cũng dùng predict_proba.
- Đã có TF-IDF+LR, LightGBM và source/length/error-analysis hooks; không cần xây lại từ đầu. 12 CSV names và nhiều PNG cho thấy đã lưu outputs lịch sử, dù chưa đủ truy xuất nguồn.

## 4. Critical Findings

Effort là ước lượng công việc kỹ thuật theo phạm vi, không phải runtime: S khoảng nửa đến một ngày, M khoảng 2–4 ngày, L khoảng 1–2 tuần; phụ thuộc data access và người thực hiện. Không suy đoán năng lực cá nhân. Severity đánh giá rủi ro với scientific claim; không có Critical security finding được chứng minh.

| ID / category / severity | Evidence/source | Problem và impact | Corrective action đề xuất | Verification method | Effort / confidence |
|---|---|---|---|---|---|
| F01 / Evaluation / High | E6 L360–368, L490–494, L524–529; E8 L434 | Labeled test chọn threshold submission và rank BEST; mất độc lập nếu dùng làm final validation/model selection. Test ROC descriptive không tự nó là leakage | Tách train/tune/calibration/final test; chọn model và threshold trước test | Lưu provenance threshold/model; final test gọi một lần sau freeze | M / cao |
| F02 / Data lineage / High | E1 L65–88; E2 L9–12; E8 L624–629; E9 L40–42, L408–455 | Hai recipe cùng output name, thiếu checksums/license/version/split IDs; không biết dữ liệu thực tế từng run | Manifest raw/processed, retain IDs, recipe hash, licenses, group IDs | Rebuild hash và sizes, reconcile historical data | M–L / cao về thiếu evidence; chưa biết data contents |
| F03 / DANN semantics / High | E3 L17–18; E5 L79–106; E4 L133 | GRL alpha=λ và loss nhân λ → encoder domain gradient −λ²∇Ld; target loader gắn với dev×15. Dev đã tham gia training không phải unseen target | Chọn objective/schedule tường minh; adaptation pool độc lập, không đánh đồng DG | Toy gradient direction/magnitude; trace target IDs và label access | M / cao |
| F04 / Experimental confounding / High | E5 L67–71; E6 L104–129, L284–286 | DANN chạy min(source,target), baseline toàn source; dev×15 đổi số source samples/updates. Run4 đổi dropout và warmup cùng lúc | Equalize source exposure/update budget; one-factor contrasts; matched tuning | Log batches/examples/updates, paired seeds | M / cao; mức lệch thực tế chưa biết |
| F05 / Results provenance / High | E11/E12; E6 run IDs; checkpoints inventory | PNG/CSV thiếu checkpoint/config/data link; tên historical/current lệch; không tái lập claims performance | Gắn run manifest, scores, data/code hash, checkpoint hash | Round-trip và recompute metrics từ prediction records | M / cao về gap |
| F06 / CLI correctness / High | E7 L110–116; E6 L272–281 | --is_threshold_only truyền pretrained_state=None, nên rơi vào nhánh training | Fail fast khi không có checkpoint, loader chỉ inference | Spy/mock đảm bảo optimizer/training không được gọi | S / cao (static) |
| F07 / Metrics/decision / Medium | E5 L167–175; E10 L60–77, L183 | F1 macro/argmax khác threshold submission; nearest TPR không đảm bảo ≥95%; thiếu calibrated operational evaluation/CI | Đặt tên metric đúng, convention ROC rõ, report achieved TPR; fixed threshold đồng nhất | Synthetic scores, compare confusion matrices tại cùng threshold | M / cao |
| F08 / Optimizer schedule / Medium | E6 L284–294; E5 L109–125 | Scheduler floor(len/accum), loop flush remainder → actual ceil; remainder vẫn chia full accum làm underweight gradient | Tính steps theo loop, normalize remainder; xét AMP skipped step | Trace update count trên số batch lẻ; compare effective gradients | S / cao |
| F09 / Label/shortcut validity / High | E8 L66–77, L333–361; E9 L158–185, L382–439 | Drop IDs, recipe-specific cleaning, human/AI cleaning khác nhau; có nguy cơ shortcuts và group overlap | Preserve lineage, matched transforms và grouped split; metadata/length baselines | Cross-split exact/near dedup; group audit; shortcut probes | M–L / vừa; chưa chứng minh leakage thực tế |
| F10 / Baseline comparability / Medium | E8 L375–391, L574–596; E6 L267 | TF-IDF random 80/10/10 khác transformer protocol; kết luận TF-IDF ceiling/DANN need được hardcode trước evidence | Dùng shared splits và tuning budget; kết luận từ results | So sánh cùng rows/scores và external holdout | M / cao |
| F11 / Reproducibility/side effects / Medium | E13; E6 L53–56; E8 L43–54; E9 L32–44; E5 L21–29 | Unpinned versions, thiếu sentencepiece explicit, import tạo dirs/download/install; loaders hardcode workers | Minimal lock/env record, pure imports, paths/worker config; không cần MLOps stack | Offline import smoke, CPU/tiny inference, env capture | M / cao |
| F12 / LoRA claims / Medium | E1 L42; E3 L45–69; E6 L267 | “~2M/125M” không có parameter log; modules_to_save nằm trong wrapper encoder nhưng heads tạo ở outer model sau đó | Đếm requires_grad và optimizer params; verify full state/adapters packaging | Compare logits sau save/load; inspect all trainable names | S / cao về structure; PEFT-version behavior chưa runtime |

## 5. Dataset and Leakage Assessment

Nguồn thực tế **chưa xác minh**: raw filename tương thích SemEval-2024 Task 8 monolingual; paper official mô tả English track và M4 extension [L12]. Không thể suy ra bản Drive là bản official nguyên trạng. `Bloomz`/`OUTFOX` trong E10 là string hiển thị hardcoded, không phải kiểm tra metadata. Train sizes, balance trước/sau, domains, generator/version, languages, length quantiles, missing/corrupt records, license và label quality đều chưa đo.

| Rủi ro | Quan sát | Diagnostic rẻ được đề xuất; chưa chạy |
|---|---|---|
| Exact duplicates | EDA in duplicate count nhưng không thấy cross-split removal; augmentation drop_duplicates(text) trong merged train | Hash raw + normalized text toàn splits, conflict labels; không tự xóa trước khi điều tra |
| Near duplicates/shared prompt/document | Random row split; IDs bị drop; augmentation không lưu abstract/document ID | Character shingles/MinHash hoặc lexical similarity theo groups; split theo original document/prompt |
| Domain–label correlation | source/model dùng để EDA; class input chỉ text | source×label×generator contingency; metadata-only và length-only classifiers |
| Target-label exposure | Target Dataset đòi label nhưng train chỉ dùng domain labels | Dùng target adapter không cần class label; audit access; không gọi đây supervised leakage khi loss không đọc label |
| Dev reuse | DANN nhận dev text; evaluate lại dev | Report adapted dev riêng; unseen holdout khác hoàn toàn |
| Generator artifacts | persona prompts, boilerplate removal, text-length targets | Raw-vs-clean comparison, lexical/char probes, matched human lengths |
| Cleaning shift | Train qua cleaning; dev/test path đọc trực tiếp | Áp dụng label-independent recipe nhất quán hoặc đánh giá raw/clean factorial |
| Preprocessing leakage | TF-IDF fit chỉ X_train đúng; rule cleaning fixed, không chứng minh học rule trên test | Freeze recipe trước holdout, record rule rationale và development data |
| Test reuse | Ranking/threshold trực tiếp từ test F01 | Fresh temporal/generator holdout sau freeze; phân biệt exploratory và confirmatory |

Không có evidence model input chứa trực tiếp `model=human` hay label: E4 chỉ tokenize text. Tuy nhiên text có thể còn artifacts; chưa kiểm tra được. Label 0 human/1 machine từ config là intended mapping, chưa validate trên records.

Hai data recipes khác nhau: EDA giữ ≥10 words rồi undersample hai nhãn; augmentation giữ ≥50 words, thêm tối đa 500 human reviews và AI theo ba personas, dedup exact text. Số “500” là cấu hình maximum, **không phải actual sample count**. Groq model string `llama3-70b-8192`, temperature 0.8, max_tokens 800 được cấu hình; chưa xác minh API từng chạy, endpoint còn available hay returned model/version. Thiếu API key sẽ chỉ thêm human PeerRead, có thể đổi source–label balance (E9 L425–442). Đây là nhánh cần kiểm tra trước khi sử dụng augmented data.

Diagnostic baselines ưu tiên: majority; length/punctuation; source-only (không đưa model metadata vốn gần label vào detector thật); word TF-IDF+LR; character n-grams+LR/linear SVM. Mục đích là phát hiện shortcut và đo giá trị thêm của transformer. Không dùng classifier trên `model` để claim phát hiện AI.

Benchmark redesign tối thiểu: train → source validation (model selection) → calibration (threshold) → locked final test; group document/prompt và near-duplicate clusters trước splitting. Chỉ thêm leave-one-generator-out khi generator metadata đủ đáng tin; chỉ cross-domain khi labels hiện diện đủ trong từng domain. Không gán source file membership thành semantic domain mà không giải thích.

## 6. Model Architecture Assessment

Ba backbones đều là practical encoder baselines cho English classification; dùng chúng năm 2026 không tự làm nghiên cứu lỗi thời. E3 lấy hidden size động, CLS đầu sequence, head Linear(h,h)→ReLU→Dropout→Linear(h,2). Attention mask được truyền. MAX_LEN=256 cắt phần đuôi; có thể bỏ toàn bộ phần AI trong mixed document. Dynamic padding multiple-of-8 đúng mục tiêu giảm padding overhead; token budget tương đương không đồng nghĩa word coverage tương đương giữa tokenizers.

Chưa có parameter count runtime. Với h=768, một head có h²+3h+2 = **592,130 parameters**; hai heads là 1,184,260, là phép tính từ kiến trúc chứ không measured model size. DANN=False vẫn tạo domain_head; parameters có thể requires_grad nhưng không nhận gradient. Encoder LoRA chi phí thêm tính theo tổng r(in+out) mỗi adapted linear; cần enumerate modules thực tế. Không dùng một tổng “125M” cho cả DeBERTa và DistilRoBERTa. Fairness cần cùng splits, selection budget, text exposure; so sánh cả equal update và inference cost, không áp cùng LR rồi gọi backbone nào tốt nhất.

LoRA r=8, alpha=16, dropout=0.1; target query/value của RoBERTa, query_proj/value_proj của DeBERTa. PEFT dự kiến freeze base encoder; outer heads tạo sau wrapping dự kiến trainable. `modules_to_save` không tự bao outer heads; full outer state_dict hiện tại có thể giữ chúng, còn adapter-only export cần xử lý riêng. Vì không có installed runtime/checkpoint, không kết luận load lỗi hoặc head bị frozen. Cần F12 checks. LoRA giảm optimizer/trainable storage nhưng vẫn phải chạy encoder và lưu activations phù hợp; không suy ra tốc độ/VRAM cụ thể từ số trainable params.

Full fine-tuning là baseline research cần xem xét ở **một backbone**, frozen embeddings là lower-cost control. Không cần chạy tất cả ba backbone nếu câu hỏi chính là low-FPR generalization.

DANN hiện là **unsupervised domain adaptation theo file split**, không tự là domain generalization. Source=train (domain 0), target=dev (domain 1); target class labels không dùng trong loss. Với Ld là trung bình source/target domain CE và α=λ:

`L_code = Lclass + λ Ldomain(GRL_α(features)); gradient_encoder = ∇Lclass − λ²∇Ldomain; gradient_domain_head = λ∇Ldomain.`

Đây là objective hợp lệ nếu cố ý, nhưng không giống dùng một hệ số λ ở encoder. Hai batch forward riêng nên không cần concat source/target tensors cùng padded length. Không có target loader nếu CLI chỉ --use_dann mà không --use_dev_x15; lúc đó domain head chỉ học domain 0, không có contrast target. Negative transfer có thể xảy ra khi domain là generator, topic hoặc style gắn với label: ép invariant có thể xóa class signal. DANN chỉ đáng giữ khi một matched adaptation experiment cho thấy benefit ổn định và không tăng human FPR.

## 7. Training Pipeline Assessment

E2/E6: AdamW lr 2e-5 hoặc 1e-5, weight_decay .01, batch 128, accumulation 2, epochs 3, patience 1, seed 42, head dropout .3/.5, linear warmup .1/.06, clipping 1.0. Đây là defaults, không chứng minh settings historical. Effective source batch thường 256 nếu đủ batches; DANN còn domain target forward nên cost cao hơn. `min(loader lengths)` và drop_last làm số source examples có thể khác baseline (F04).

Các điểm đúng: train() mỗi epoch; zero_grad trước loop và sau update; loss chia accumulation; unscale trước clipping; evaluate @no_grad + eval(); checkpoint chọn strict source-val macro-F1 improvement rồi load best trước final evaluation. best_state CPU copy được tạo nhưng không dùng làm fallback; best_f1 khởi tạo 0 nên nếu không cải thiện hoặc có NaN, không bảo đảm tồn tại best mới. Run ID reuse có thể load best cũ vì không kiểm manifest. Không xác nhận tình huống này đã xảy ra.

F08: loop flush remainder nhưng scheduler dùng floor; cần ceil nhất quán. Average loss hiện là trung bình batch means; evaluation batch cuối nhỏ làm loss khác sample-weighted mean, không làm F1/AUC sai vì chúng gom theo sample. AMP luôn bfloat16 theo device.type, GradScaler CUDA được tạo trong run_single; hardware support/CPU fallback cần kiểm tra, không giả định mọi GPU hỗ trợ BF16. Scheduler hiện step sau scaler.step mà không kiểm skipped optimizer update.

Seed Python/NumPy/Torch/CUDA có đặt; PYTHONHASHSEED đặt sau process startup không retroactively đổi hash initialization. Chưa có deterministic kernels/worker/generator manifest; không cam kết bitwise reproduction. Patience 1/3 epochs và single seed có thể tạo high variance; không có curves/data để chẩn đoán under/overfitting.

Resume: E5 có run_already_done helper và optimizer/scheduler save/load; current E6 run_all không gọi skip helper, không restore epoch/RNG/scaler để resume. README “tự bỏ qua final” chưa được code path hiện tại chứng minh. Không chạy CLI --help vì import ablation tạo output dirs; EDA import có thể download NLTK, augmentation import có thể pip install. Đây là lý do audit chỉ static.

## 8. Experimental Design Assessment

12 configs được xác nhận là **3 backbones × 4 settings**, không phải 12 independent architecture discoveries. Tất cả đều LoRA=True.

| Backbone | Baseline | DANN default | DANN low LR | DANN dropout+warmup |
|---|---|---|---|---|
| roberta-base | run1_baseline | run2_dann_default | run3_dann_lr_low | run4_dann_dropout_warmup |
| microsoft/deberta-v3-base | run1_deberta_base | run2_deberta_dann | run3_deberta_dann_lr_low | run4_deberta_dann_dropout_warmup |
| distilroberta-base | run1_distil_baseline | run2_distil_dann_default | run3_distil_dann_lr_low | run4_distil_dann_dropout_warmup |

Baseline: DANN=False/dev×15=False, lr 2e-5/dropout .3/warmup .1. Default DANN bật cả DANN và dev×15. Low LR chỉ đổi lr=1e-5 so với DANN default. Run4 đổi cả dropout=.5 và warmup=.06. Cả 12 dùng seed 42, không có seed variance estimate. Không có LoRA on/off contrast; không thể claim LoRA cải thiện accuracy hay compute từ matrix này. Không thể tách hiệu ứng dropout khỏi warmup; không thể tách domain adaptation khỏi exposure changes nếu loader budgets không được đối chiếu.

E8 đã có linear baseline nhưng khác train/val/test scheme, balancing và preprocessing provenance chưa thống nhất. Hardcoded print_conclusion nói TF-IDF đã đạt ceiling và cần DANN, kể cả khi results trái ngược; đó là text của tác giả code, không phải scientific conclusion. Cần matched controls trước khi gán thắng/thua. Ưu tiên giữ một backbone, một protocol và paired seed comparison; chỉ mở rộng khi result trả lời RQ cụ thể.

## 9. Evaluation and Results Assessment

Positive class intended là Machine=1. Current main evaluation trả **macro-F1**, accuracy, CE, probabilities; ROC-AUC dùng probabilities đúng. Error analysis có classification report/CM/ROC, PR plotting ở một số đường dẫn; không đồng nghĩa main result JSON có đầy đủ PR-AUC, subgroup rates hoặc calibrated thresholds. Weighted-F1/per-class precision/recall chỉ có thể xuất qua report theo code; chưa đối chiếu historical outputs. Không có verified CI, calibration, repeated-seed results hoặc deployment threshold.

FPR@95TPR hữu ích khi ưu tiên sensitivity nhưng không trực tiếp đáp ứng “ít tố nhầm human”; cần song song **TPR tại FPR budget**, precision theo prevalence và confidence interval. `argmin(abs(tpr-.95))` có thể chọn TPR dưới .95; cần công bố achieved operating point hoặc conservative rule. ROC test curve là descriptive evaluation hợp lệ; sử dụng test-selected threshold để deployment hoặc chọn BEST rồi báo cùng test là vấn đề F01.

Softmax probability không mặc nhiên là calibrated probability tác giả sử dụng AI. Cần reliability/Brier/ECE trên holdout, calibration trên calibration split, và kiểm tra sau shift. Abstention có thể dựa trên ngoài phạm vi domain/language/length và uncertainty; high softmax không phát hiện chắc OOD. Report coverage, selective error và review workload; không dùng abstention để che recall giảm.

**Ví dụ giả định, không phải kết quả dự án:** trong 10,000 văn bản, prevalence AI=1%, TPR=80%, FPR=1% → TP=80, FP=99, precision=80/179≈44.7%. Với prevalence=10%, cùng rates → TP=800, FP=90, precision≈89.9%. Công thức `PPV = π·TPR / [π·TPR + (1−π)·FPR]`. Threshold không thể chọn chỉ bằng balanced benchmark F1. Nếu không thấy FP trong n human independent samples, upper 95% bound xấp xỉ 3/n; muốn bound dưới .1% cần khoảng 3,000 mẫu phù hợp, vẫn chưa bảo đảm mọi subgroup/shift.

| Điều kiện | Failure mode / yêu cầu evaluation |
|---|---|
| Unseen generators/model upgrades | Signal cũ đổi; temporal/model-family holdout, không infer từ random split |
| Domain/language shift | Formal human giống AI; group metrics, matched source-label support |
| Tiếng Việt/đa ngôn ngữ | Current intended data English, chưa có verified Vietnamese test; không dịch threshold hoặc dùng English tokenizer làm bằng chứng hỗ trợ |
| Short text | Ít signal, discrete ROC/unstable rates; length bins và abstain policy |
| Paraphrase/edit/translation | Signal yếu hoặc false positives do translation; paired transforms của cả human lẫn AI |
| Mixed authorship | Một binary whole-document label không mô tả mức can thiệp; define process/segment target trước |
| Adversarial evasion | Adaptive attackers khác one-shot benchmark; threat model và budget rõ |

AI-generated là nội dung sinh theo generation protocol; AI-assisted có thể chỉ brainstorm; AI-edited có human draft rồi polishing; mixed authorship có phần của cả hai. Đây không phải cùng target label tự nhiên. Văn bản cuối đơn lẻ không luôn xác định được process. Cần policy label tách origin/process/violation; detector không quan sát được prompt hay drafts không nên claim đo phần trăm đóng góp trí tuệ. APT-Eval trực tiếp nêu vấn đề polishing [L4].

Operational costs: encoder inference tương đối nhẹ hơn hai causal LMs lớn, nhưng phải đo end-to-end latency gồm tokenization, document chunking, hardware và batch size. Chưa có máy/hardware budget nên không đưa ms, VRAM hoặc giờ train. DANN thêm target pass khi train; inference chỉ class output nhưng current forward vẫn tính domain_head nếu enabled. Maintenance gồm threshold review, drift monitoring, fresh human controls, generator metadata và recalibration; average benchmark accuracy không phản ánh các chi phí này.

## 10. Literature Review

### 10.1 Search scope và current landscape

Tra cứu thực tế 2026-12-12 bằng web search, ACL Anthology, arXiv, PMLR, JMLR, Nature search/PDF và official technical/product documentation. Ưu tiên 2025-06 đến 2026-12; bổ sung 2023–2025 foundational/negative results. Đây là targeted review cho quyết định dự án, không systematic review/complete bibliographic census. Search index crawl date không được dùng làm publication date. Không dùng aggregator leaderboard để gọi SOTA, không dùng Reddit hoặc Wikipedia làm evidence trọng yếu.

Timeline được kiểm chứng: 2024 có encoder supervised baselines, zero-shot likelihood baselines và RAID; watermark production evidence của SynthID xuất hiện cùng năm. 2025 có đánh giá độc lập về attacks/unseen distributions và AI-polishing. 2026 tiếp tục có multilingual/refinement benchmarking, realistic web evaluation và interpretable feature analysis. Điều này hỗ trợ kết luận **mở rộng trọng tâm sang realistic evaluation/process-aware labels**, không chứng minh post-hoc detection bị thay thế hay cả ngành chuyển sang provenance [L1–L7, L10].

### 10.2 Source ledger

Các nguồn “abstract/metadata” chỉ được dùng trong đúng phạm vi đó. Full text accessible nghĩa là đã mở PDF text và đọc phần liên quan, không nghĩa đã tái lập mọi bảng. Với bài nhiều tác giả, tên rút gọn et al.; official linked entry chứa danh sách đầy đủ.

| ID | Verified title / authors / publication | Status / official URL / access | Evidence, limitations và relevance |
|---|---|---|---|
| L1 | **RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors** — Liam Dugan, Alyssa Hwang, Filip Trhlík, Andrew Zhu, Josh Magnus Ludan, Hainiu Xu, Daphne Ippolito, Chris Callison-Burch; ACL, 2024-08; arXiv v1 2024-05-13 | Peer-reviewed conference; [official](https://aclanthology.org/2024.acl-long.674/), DOI 10.18653/v1/2024.acl-long.674; abstract/metadata | >6M generations, 11 models, 8 domains, 11 attacks, 4 decoding strategies; supports challenge design, không chứng minh mọi contemporary detector thất bại |
| L2 | **Fast-DetectGPT: Efficient Zero-Shot Detection of Machine-Generated Text via Conditional Probability Curvature** — Guangsheng Bao, Yanbin Zhao, Zhiyang Teng, Linyi Yang, Yue Zhang; ICLR 2024; v1 2023-10-08, v3 2024-12-16 | Conference paper, arXiv camera-version entry; [official record](https://arxiv.org/abs/2310.05130); abstract/metadata + repo | Conditional curvature thay perturbation; claimed speedup là so với DetectGPT trong paper, không benchmark latency cho repo này |
| L3 | **A Practical Examination of AI-Generated Text Detectors for Large Language Models** — Brian Tufts, Xuandong Zhao, Lei Li; Findings NAACL, 2025-04 | Peer-reviewed Findings; [official](https://aclanthology.org/2025.findings-naacl.271/), DOI 10.18653/v1/2025.findings-naacl.271; abstract/metadata | 7 named detectors, unseen domains/models và prompting attacks; một số settings TPR tại FPR=.01 xuống 0. Không extrapolate thành mọi setting hoặc mọi sản phẩm |
| L4 | **Almost AI, Almost Human: The Challenge of Detecting AI-Polished Writing** — Shoumik Saha, Soheil Feizi; Findings ACL, 2025-07 | Peer-reviewed Findings; [official](https://aclanthology.org/2025.findings-acl.1303/), DOI 10.18653/v1/2025.findings-acl.1303; abstract/metadata | APT-Eval 15K, 12 detectors, varying polishing; relevant label ambiguity. Không biến minimal editing thành proven violation |
| L5 | **DetectRL-X: Towards Reliable Multilingual and Real-World LLM-Generated Text Detection** — Junchao Wu et al. (Yefeng Liu, Chenyu Zhu, Hao Zhang, Zeyu Wu, Tianqi Shi, Yichao Du, Longyue Wang, Weihua Luo, Jinsong Su, Derek F. Wong); ACL, 2026-07 | Peer-reviewed long paper; [official](https://aclanthology.org/2026.acl-long.1773/), DOI 10.18653/v1/2026.acl-long.1773; full-text PDF phần benchmark + repo | 8 languages, 6 domains, 4 commercial generators; 3.456M samples và binary/ternary/refinement/attacks. Generators ghi DeepSeek-V3, Gemini-2.5-flash, GPT-4o, Qwen-Max. Không chứng minh tiếng Việt hoặc operational deployment |
| L6 | **PAWN++ in the Wild: Evaluating AI-Generated Text Detection on the Web** — Oleg Chernikov, Evgenii Ptitsyn, Albina Burlova; WaC-13, 2026-10-29 | Proceedings workshop peer-reviewed; [official](https://aclanthology.org/2026.wac-1.25/), DOI theo entry 10.18653/2026.wac-1.25; PDF full text phần method/eval + repo | Learned head trên hai frozen LM probes; WATTLE 41,300. MAGE AUROC ~98.4 nhưng WATTLE overall 70.1/frontier rewrites 58.1; no evaluated system >12% TPR tại 1% FPR ở frontier rewrites. Đây là benchmark riêng, không deployment audit |
| L7 | **A Systematic Analysis of Linguistic Features in AI-Generated English Text Detection Across Domains and Models** — Yassir El Attar, Esra Dönmez, Maximilian Maurer, Agnieszka Falenska; Findings IJCNLP-AACL, 2026-11 | Peer-reviewed Findings; [official](https://aclanthology.org/2026.findings-aacl.10/), DOI theo entry 10.18653/2026.findings-aacl.10; abstract/metadata | 284 features, 30 LLMs, 10 English domains; nhiều cues phụ thuộc context, lexical richness tương đối robust trong study. Hợp làm diagnostic, không “AI style fingerprint” universal |
| L8 | **Spotting LLMs With Binoculars: Zero-Shot Detection of Machine-Generated Text** — Abhimanyu Hans, Avi Schwarzschild, Valeriia Cherepanova, Hamid Kazemi, Aniruddha Saha, Micah Goldblum, Jonas Geiping, Tom Goldstein; ICML, 2024-07-21–27 | Peer-reviewed; [PMLR 235](https://proceedings.mlr.press/v235/hans24a.html); abstract/metadata + repo | Contrast two pretrained LM scores; strong original low-FPR controlled results. L3/L6 show transfer limitations; zero-shot không miễn calibration |
| L9 | **Scalable watermarking for identifying large language model outputs** — Sumanth Dathathri, Abigail See, Sumedh Ghaisas, Po-Sen Huang, Rob McAdam et al.; published online 2024-10-23, Nature 634:818–823 | Peer-reviewed; [official](https://www.nature.com/articles/s41586-024-08025-4), DOI 10.1038/s41586-024-08025-4; search/PDF excerpts; HTML open thất bại | SynthID-Text, Gemini deployment/quality experiment reported bởi chính tác giả nhà cung cấp; evidence pipeline integration, không independent audit của arbitrary pasted text |
| L10 | **Robustness Assessment and Enhancement of Text Watermarking for Google's SynthID** — Xia Han, Qi Li, Jianbing Ni, Mohammad Zulkernine; v1 2025-08-27, v2 2025-10-21 | [arXiv](https://arxiv.org/abs/2508.20228); entry ghi accepted TrustCom2025, chưa xác minh proceedings/DOI; abstract/metadata | Paraphrase/copy-paste/back-translation weaken SynthID; SynGuard là proposed remedy. Không gọi final peer-reviewed venue record đã xác minh hoặc general solution |
| L11 | **Domain-Adversarial Training of Neural Networks** — Yaroslav Ganin, Evgeniya Ustinova, Hana Ajakan, Pascal Germain, Hugo Larochelle, François Laviolette, Mario Marchand, Victor Lempitsky; JMLR 17(59), 2016-04 | Peer-reviewed journal; [official](https://jmlr.csail.mit.edu/papers/v17/15-239.html); abstract/metadata | Labeled source + unlabeled target adaptation; nền tảng để phân biệt DA/DG, không evidence DANN hữu ích cho detector này |
| L12 | **SemEval-2024 Task 8: Multidomain, Multimodel and Multilingual Machine-Generated Text Detection** — Yuxia Wang et al.; SemEval 2024; arXiv v1 2024-04-22 | Shared-task proceedings; [official PDF](https://aclanthology.org/2024.semeval-1.279.pdf), [arXiv](https://arxiv.org/abs/2404.14183); abstract/front-page + official repo search | English/multilingual detection, generator attribution, boundary task. Dataset naming phù hợp repo nhưng chưa đối chiếu hash Drive |
| L13 | **Can AI-Generated Text be Reliably Detected?** — Vinu Sankar Sadasivan, Aounon Kumar, Sriram Balasubramanian, Wenxiao Wang, Soheil Feizi; preprint 2023, TMLR 2025-01 | Peer-reviewed journal version ghi trên [OpenReview PDF](https://openreview.net/pdf/a06fe5303ab3d0c635e565d4eae91e5ab7ac8175.pdf), [arXiv](https://arxiv.org/abs/2303.11156); metadata/front-page/search excerpts | Theoretical/attack limits là conditional distribution/attacker arguments; không dùng làm bằng chứng impossibility cho mọi fixed constrained setting |

### 10.3 Taxonomy và fit

| Nhóm / vấn đề được giải quyết | Access cần / arbitrary external text? | Robustness và failures | Data/compute/operations, availability và fit |
|---|---|---|---|
| Supervised classification: học separation theo labeled protocol | Chỉ text khi infer; arbitrary text nhận được score, không tự validated | Mạnh trong covered distribution; unseen generators, style và label ambiguity [L3–L6] | Encoder cost vừa; repo hiện có, nhưng data/license chưa rõ. **Practical candidate** và baseline bắt buộc |
| Word/char statistical + linear; interpretable features | Text; không cần generator | Shortcut hoặc signal hữu ích; domain dependent [L7] | CPU, dễ inspect; sklearn đã listed. **Practical candidate** ưu tiên |
| Likelihood/zero-shot: curvature, LM contrast | Local scoring/sampling LM token probabilities; true generator access không bắt buộc nếu dùng proxy; không chỉ text API bất kỳ | No supervised detector training ≠ no domain assumptions; failure khi distribution/rewrites đổi [L2,L3,L8] | Fast-DetectGPT [code MIT](https://github.com/baoguangsheng/fast-detect-gpt); Binoculars [BSD-3-Clause](https://github.com/ahans30/Binoculars). Weights/base-LM/data terms riêng. **Practical candidate** trên subset khi GPU cho phép |
| Generalization/robustness: held-out generator/domain/time, adversarial training/DA | DG không target deployment text; DA cần target unlabeled pool | Dataset diversity + protocol quan trọng; DANN không đảm bảo tránh negative transfer [L1,L5,L11] | Reuse encoder/data infrastructure. **Research frontier** theo research question; **practical candidate** cho repo |
| Hybrid frozen-LM evidence + learned head (PAWN++) | Hai local LM probes, labeled head training; external text có score | WATTLE minh họa huge benchmark-to-web gap [L6] | [Repo](https://github.com/OlegHSE/PAWN-in-the-Wild) có code/checkpoint link, code AGPL-3.0, two 1B probes + 2.7M head theo README; data/weights terms cần đọc riêng. **Optional practical/research**, không ưu tiên hơn baseline |
| Watermark detection | Generation hook/key hoặc authorized detector; chỉ covered pipeline | Positive evidence watermark, absence không chứng minh human; short/low-entropy text và edits weaken [L9,L10] | [SynthID docs/code integration](https://huggingface.co/blog/synthid-text) có implementation; key và model terms riêng. **Deployment candidate** trong controlled generation; **unsuitable** làm detector phổ quát cho current dataset |
| Signed provenance/content credentials | Original asset/manifest, signer trust, preserved chain | Xác minh signed assertions/integrity; không xác minh mọi statement đúng hay tác giả tự viết. Copy/paste có thể mất metadata | [C2PA spec 2.3](https://spec.c2pa.org/specifications/specifications/2.3/specs/C2PA_Specification.html) đã mở; không khẳng định là version mới nhất (navigation có 2.5). Text khó giữ file-level provenance; [ACSC analysis](https://www.cyber.gov.au/publication/content-credentials-strengthening-multimedia-integrity-in-the-generative-ai-era). **Deployment candidate** nếu workflow controlled; **unsuitable** retrofit vào arbitrary raw text |
| Process/authorship evidence | Revision history, drafts, disclosed tool use, oral explanation; cần consent/access | Direct evidence về quá trình nhưng logs incomplete, nhập từ ngoài, policy ambiguity | [Turnitin Clarity docs](https://guides.turnitin.com/hc/en-us/articles/36916426919949-Reviewing-the-Writing-Report) có timeline/pasted-text workflow; product capability, chưa efficacy trial. **Conditional pivot** cần stakeholder |
| Risk-based triage | Detector + metadata/policy + human review | Có thể tối ưu review workload; errors/human automation bias vẫn còn | **Deployment candidate** chỉ sau prospective local validation, appeal và cost analysis; hiện repo chưa đạt |

Watermark hỏi “có evidence thuộc generator có nhúng mark không?”, provenance hỏi “ai ký những assertions gì và asset có bị đổi không?”, post-hoc hỏi “text giống phân phối nào?”. Chúng bổ sung nhau, không thay thế tương đương. Không có mark/manifest không suy ra human. Cả ba không trả lời tự động “có gian lận/chất lượng kém hay không”.

### 10.4 Resource availability và khoảng trống

DetectRL-X [official code/data repo](https://github.com/ATH-MaaS/Marco-LLM/tree/main/DetectRL-X) truy cập được sau redirect; paper/link có data/evaluation framework. Chưa xác minh đầy đủ licenses của mọi underlying human corpus, model weights hoặc row-level provenance; cần kiểm trước download/reuse. WATTLE/PAWN++ có code và checkpoint link, không đồng nghĩa mọi underlying web text có redistribution rights. Fast-DetectGPT repo có update note 2026-01-31 về đổi probes; đây là maintainer claim, không independent replication. Không suy ra modern probes luôn thắng trên dữ liệu dự án.

Chưa xác minh phương pháp nào đứng đầu mọi benchmark, chưa có external validation tiếng Việt, chưa có production efficacy audit cho use case người dùng. Một vài bài 2026 không đủ chứng minh community consensus; ba hướng được nhiều nguồn hỗ trợ là realistic distribution shifts, mixed/process labels và complementary verification pipelines. Không có bằng chứng để nói detection “đã chết”, hoặc mọi doanh nghiệp đã chuyển trọng tâm.

## 11. Reproducibility and Engineering Assessment

Giữ module boundaries hiện có; không cần feature store, Kubernetes hoặc orchestration service. Những phần thiếu có giá trị trực tiếp: manifest config/data/code, exact environment, prediction records và một README protocol giải thích DA vs DG. Tracking W&B hữu ích nhưng không thay thế artifacts có thể đọc offline. Requirements dùng >= nên không tái lập môi trường historical; không biết installed torch/PEFT behavior từ requirements. Sentencepiece được README yêu cầu cho DeBERTa nhưng không explicit trong E13.

E2 NUM_WORKERS/PIN_MEMORY không điều khiển hết loader vì E4 hardcode 12/True. Paths notebook/CLI khác `/content`, Drive, `/workspace`; cần cấu hình có validation thay vì sửa source. Error handling hiện có skip broad exceptions khi parse PeerRead (E9 L82–99/L260–268), có nguy cơ silent sample loss; cần counts/reasons. Groq retry tiến qua abstract mới, không bảo đảm paired generation; chưa có prompt/version logs. Không log secrets hoặc redistribute dữ liệu chưa có quyền.

Tests đề xuất chỉ correctness essentials F03/F06/F07/F08/F12 và data contract; không viết hàng loạt tests mirror implementation. Runtime hiện chưa verify: import, tokenizer target names, trainable parameter set, BF16/device, full checkpoint/adapters, CLI inference. Không thực hiện vì import side effects/data/weights thiếu; không nên report “tests passed”.

Kiểm tra nhẹ cuối audit: tải source Python nhỏ vào bộ nhớ từ SHA cố định và dùng Python `ast.parse`, không import/execution project, không ghi cache. **10/10 file Python parse thành công**, AST xác nhận `ABLATION_RUNS` có **12** entries. Đây chỉ là syntax/static verification, không kiểm tra dependencies hoặc runtime correctness. SHA-256 prefixes để đối chiếu nội dung đã đọc: ablation.py `42c847ca46061fcf`; cli.py `0de4dcc4910e7573`; configs/config.py `1624e0181826c0ac`; src/model.py `36cabcf51b60160b`; src/dataset.py `6da5d4e831878466`; src/train.py `b6ef4cca017f8c76`; src/error_analysis.py `8cab5274c01af43f`; src/plots.py `cdde510b7d364186`; notebooks/eda.py `fc2b659d1db260dd`; notebooks/data_augmentation.py `0d3b5a1da7420611`.

## 12. Alternative Research Directions

### 12.1 Use-case viability

| Use case / người dùng và nhu cầu | Quyết định / vì sao cần AI origin / detector có giải quyết? | Data/access | FP/FN hậu quả và reliability limits | Evidence adoption/effectiveness / student fit |
|---|---|---|---|---|
| Academic integrity / giảng viên | Chọn bài để trao đổi khi policy cấm một số AI use; origin chỉ một phần violation. Tín hiệu review, không disciplinary verdict | Bài đúng ngôn ngữ/length, policy, drafts, calibration human samples | FP tố oan; FN bỏ qua misuse. Editing, non-native style, translation, short/mixed text | [Turnitin current guide](https://guides.turnitin.com/hc/en-us/articles/22774058814093-Using-the-AI-Writing-Report): active feature, ≥300 words qualifying prose, cảnh báo sole basis. [Vanderbilt 2023 decision](https://www.vanderbilt.edu/brightspace/2023/08/16/guidance-on-ai-detection-and-why-were-disabling-turnitins-ai-detector/): một institution disabled; không generalize toàn ngành. Student: benchmark tốt, accusation app không phù hợp |
| Publishing/editorial / editor | Kiểm disclosure, gửi tác giả xác nhận, ưu tiên fact/reference review; AI origin không đo factuality | Manuscripts, policy, versions, sources | FP hại uy tín; FN undisclosed use. Professional editing/rewrite làm target mơ hồ | Trong nguồn primary đã mở chưa có independent adoption/effectiveness đủ để khẳng định rộng. Student: chỉ narrow triage pilot có editor/data |
| Moderation/spam/abuse / trust & safety | Prioritize spam/campaign review; cần harmful behavior, không chỉ generation origin | Text + account/rate/link/repeated-content labels | FP khóa human; FN abuse lọt. AI benign và human spam phá origin proxy | Chưa xác minh production efficacy trong review này. Student: pivot spam-quality task chỉ khi có behavior labels; current binary labels không đủ |
| Enterprise governance / content owner | Disclosure/audit trong sanctioned writing pipeline; có thể trực tiếp log generation | Authorized generation/revision logs, policy/access controls | FP cản workflow; FN bỏ use ngoài pipeline. Missing logs không chứng minh vi phạm | Clarity có process tooling [docs](https://guides.turnitin.com/hc/en-us/articles/36916426919949-Reviewing-the-Writing-Report), SynthID có integrated generator evidence [L9]; không chứng minh enterprise text-detector adoption. Student: phù hợp nếu có partner; chưa có |
| Forensics/research/corpus curation / researcher | So sánh detector, characterise synthetic contamination, select review samples; cần confidence và sampling design | Known/controlled labels, provenance, held-out families/time | FP loại nhầm human; FN contamination. Raw predicted fraction không phải prevalence nếu sensitivity/specificity chưa calibrated | RAID/DetectRL-X/WATTLE là concrete research uptake qua benchmark publications [L1,L5,L6], không commercial success. Student: phù hợp nhất |

Các nguồn trên chứng minh tồn tại sản phẩm hoặc quyết định tổ chức cụ thể; không cung cấp market share, audited adoption counts hay net operational benefit. Sàng lọc cần đo precision và workload; cung cấp signal cần explanation về giới hạn; kết luận cần independent corroboration phù hợp policy. Repository hiện chỉ hỗ trợ nghiên cứu tín hiệu, chưa chứng minh hai vai trò sau.

### 12.2 So sánh phương án

| Tiêu chí | A — tinh chỉnh kiến trúc hiện tại | B — simplify + benchmark | C — generalization/low-FPR cụ thể | D — related pivot |
|---|---|---|---|---|
| Nhu cầu/user | Chưa xác định, generic detector | Researcher/reviewer cần reliable comparisons | Researcher/corpus reviewer trong English domain đã chọn | Benchmark toolkit; hoặc process-verification partner |
| RQ/value | LoRA/DANN có giúp? bị F02–F05 chặn | Baseline còn đứng khi protocol sửa? | Threshold transport dưới generator/domain shift | Có thể quyết định đáng tin hơn nhờ process evidence? |
| Novelty | Chủ yếu replication/engineering | Evaluation engineering, chưa paper novelty | Potential empirical contribution nếu gap rõ và benchmark sạch; chưa claimed novel | Toolkit engineering; workflow study chỉ novel nếu có evidence |
| Data/labels/access | Current lineage thiếu | Có thể dùng current data khi reconcile | Cần group/generator metadata và holdout độc lập | Toolkit tái dùng labels; workflow cần logs/consent mới |
| Difficulty/compute | Cao tương đối: 12 runs, DANN tuning | Thấp–vừa, CPU probes + 1 encoder | Vừa, inference/evaluation nhiều hơn extra architecture | Toolkit thấp–vừa; process collection khó hơn compute |
| Reproducibility | Thấp hiện tại | Cao nếu manifests/scores | Cao nếu protocol/holdouts public hợp quyền | Cao cho toolkit; phụ thuộc partner cho workflow |
| Risks | Negative transfer, overfitting test, architecture story yếu | Ít novelty nếu chỉ bảng metrics | Distribution shift vẫn fail; no universal deployment claim | Data access, privacy; đổi target quá rộng |
| Learning/interview value | Optimization/GRL tốt nếu controls đúng | Data integrity, metrics, experiment design rất dễ bảo vệ | Statistical reasoning/generalization, phù hợp research intern | Evaluation software phù hợp ML/NLP engineering |
| Reuse | Hầu hết code, nhưng giữ complexity | Dataset/inference/heads/plots; bỏ DANN mặc định | E3–E5 + error analysis; DANN optional control | Protocol/metrics/plots/config; model tùy task |

**Ưu tiên B→C:** “Khả năng chuyển threshold ở FPR thấp khi generator/domain thay đổi, với abstention và human controls”. B là bước prerequisite, C là mục tiêu nghiên cứu, không hai dự án song song. Use case ban đầu là research/corpus triage English; không chọn academic sanctions. **Dự phòng B/D-toolkit:** nếu metadata không đủ cho held-out-generator test, vẫn tạo benchmark audit/evaluation có giá trị và honest limitations. Workflow pivot chỉ chọn khi data owner xác nhận nhu cầu, logs và acceptance criteria; không chuyển sang RAG/agents chỉ vì phổ biến.

Đổi khuyến nghị khi: có prospective data chứng minh generic detector operationally useful; DANN matched-budget giảm FPR mà giữ recall ổn định qua seeds; hoặc dữ liệu không có quyền sử dụng/không thể recover provenance. Trường hợp cuối chuyển sang licensed benchmark subset/toolkit trước, không tự scrape hoặc generate paid data.

## 13. Proposed Research Questions and Hypotheses

Mọi hypothesis sau chưa thử nghiệm. Acceptance thresholds là **đề xuất để pre-register**, không kết quả hoặc cam kết stakeholder. Cần chọn review budget trước final evaluation.

| RQ / hypothesis | Independent variables | Dependent variables | Controls/baselines | Acceptance / falsification |
|---|---|---|---|---|
| RQ1: transformer còn thêm giá trị sau leakage control? H1: encoder cải thiện low-FPR recall so với sparse baselines | Model family (word/char LR, frozen features, one encoder) | TPR@1% FPR, fixed-threshold FPR/TPR, PR-AUC, CI, cost | Shared grouped splits, same text policy và tuning budget; majority/length probes | Chỉ claim gain nếu paired group-bootstrap CI của ΔTPR >0 và không vi phạm FPR budget. Không gain: ưu tiên simpler model |
| RQ2: threshold source có transport không? H2: unseen generator/domain làm FPR/recall lệch dù AUROC cao | Held-out family/domain; calibration source | FPR, recall, PPV scenarios, worst-group, coverage | Model và threshold frozen, same human controls; no target adaptation | Research success là estimate có CI, kể cả hypothesis bị bác. Deployment gate minh họa: FPR upper CI≤1%, recall lower CI≥50% trong phạm vi đã chọn; chỉ dùng nếu stakeholder chấp nhận |
| RQ3: DANN có lợi ngoài thêm target exposure? H3: có cải thiện so với matched source-only | DANN off/on, schedule single vs squared nếu có rationale; target pool availability | Δlow-FPR recall, human FPR, source accuracy, domain accuracy | Same source updates/seeds/batches, independent adaptation pool; không target class loss | Giữ DANN chỉ nếu benefit ổn định trên ≥3 paired seeds và independent target test, không source degradation ngoài budget đã định |
| RQ4: labels/robustness với editing có hợp lý? H4: light edits làm score shift ngay khi process label khác | Human/AI process + transform type/intensity, length | Score shifts, FP human-edited, recall fully generated, abstention | Paired originals, same transform trên hai labels; document-level grouping | Không gọi correctness binary trên mixed khi policy chưa rõ; báo process-specific confusion; dừng nếu không có trustworthy labels |

CI bootstrap theo document/prompt group, không coi các rewrites của cùng original là independent. FPR confidence dùng human counts và binomial interval phù hợp; seed variance và sampling uncertainty là hai nguồn khác nhau. Research acceptance không đồng nghĩa deployment acceptance.

## 14. Proposed Experiment Matrix

Chưa chạy bất cứ experiment nào dưới đây. Relative compute: CPU nhỏ, encoder nhỏ/vừa, two-LM inference cao hơn; không có GPU/runtime estimate. Download/model/API và mọi implementation cần approval ngoài audit. Mỗi hàng dùng controls ở RQ tương ứng.

| ID / class | Objective | Configuration / controls | Metrics / deliverable | Dependencies | Priority / compute assumption |
|---|---|---|---|---|---|
| CK01 correctness | Xác nhận dataset identity | Schema/hash/license; IDs/source×label/model/length/null; raw vs processed | Manifest và leakage/quality counts | Data access, F02 | P0 / CPU scan, bounded sample trước |
| CK02 correctness | Audit split independence | Exact/normalized duplicates, near-dup candidates, shared groups | Overlap groups và split policy | CK01 | P0 / CPU; avoid all-pairs quadratic |
| CK03 correctness | GRL/schedule/accumulation | Tiny synthetic tensors; odd batch count; no pretrained weights | Gradient sign/magnitude, update counts | Implementation approval | P0 / CPU seconds-scale expectation, chưa đo |
| CK04 correctness | Restore/CLI paths | Small stub + existing checkpoint nếu được cấp; no train in threshold-only | Logit equality/tolerance, trainable names, no optimizer call | CK03, checkpoint/environment | P0 / CPU or single forward |
| CR01 core | Cheap shortcut detection | Majority/length/source-only; word/char LR on shared split | Macro/per-class F1, PR-AUC, TPR@FPR, human FPR | CK01/02 | P1 / CPU |
| CR02 core | Reliable encoder comparison | One backbone LoRA; one frozen-feature control; same split/calibration | CR01 metrics + latency/peak memory measured | CK03/04, CR01 | P1 / encoder; one seed screening |
| CR03 core | Transport threshold | Freeze CR01/02 models; one unseen family and one domain holdout if metadata supports | Fixed-threshold rates, CIs, worst group, coverage | CR01/02, sufficient human sample | P2 / mostly inference |
| CR04 core | Confirm key comparison | Three paired seeds only for strongest simple baseline and encoder | Δmetrics/CI/seed distribution | CR03 meaningful gap | P2 / bounded encoder retrains |
| OP01 optional | Test adaptation value | Source-only vs DANN single-factor; equal source updates, independent adaptation pool | RQ3 metrics + training stability/domain accuracy | CK03, CR03/04; valid target availability | P3 / target pass adds cost |
| OP02 optional | Practical likelihood baseline | Fast-DetectGPT OR Binoculars, bounded representative subset; local probes | Same low-FPR metrics + inference resource measurements | License/weights/hardware approval | P3 / relatively high inference |
| OP03 optional | Editing/length sensitivity | Paired licensed existing transforms, length bins; human controls too | Process-specific FP/FN and score drift | Label policy, groups, no paid generation by default | P3 / inference; generation extra approval |
| OP04 optional | Parameter efficiency question | Full fine-tune vs LoRA on one backbone, matched tuning/updates | Accuracy trade-off + measured trainable count/memory/time | Only if efficiency is selected RQ | P5 / higher training cost |
| OP05 optional | New benchmark transfer | Licensed bounded WATTLE/DetectRL-X slice, frozen threshold | External transfer, no tuning on test | Data terms, target definition | P5 / inference, no full download by default |

Không chạy 12 current runs trước CK/CR. Không làm every-domain leave-one-out nếu không đủ support. Nếu chỉ có một generator hoặc thiếu group IDs, bỏ generator-generalization claim, dùng scope hẹp và ghi uncertainty. High information/compute: CK01/02 → cheap probes → one encoder → frozen-threshold transfer, rồi mới architecture experiments.

## 15. Prioritized Improvement Roadmap

**Đây chỉ là đề xuất. User chưa cấp quyền implementation.** Approval gates là các quyết định tương lai, không chặn việc hoàn tất audit hiện tại. Effort không bao gồm chờ data/compute.

| Phase | Objective / tasks | Dependencies | Deliverables / acceptance criteria | Human approval gate |
|---|---|---|---|---|
| P0 Correctness and data integrity | F01–F03/F06/F08: manifest, split/label contract, threshold separation, GRL/optimizer/restore checks | Data identity và rights | CK01–04, zero unresolved critical split contamination hoặc explicit exclusion; no-train threshold-only; gradients match intended objective | Duyệt data access/license và phạm vi code fixes trước sửa |
| P1 Reliable baseline and evaluation | Shared split + cheap probes + one encoder, calibration/low-FPR reporting | P0 pass | CR01/02 scores/config/checkpoint manifests, meaningful human sample CIs; all thresholds từ calibration | Duyệt backbone, GPU/time cap và operational error budget |
| P2 Core research | Threshold transport theo generator/domain; pre-register RQ và paired seeds | P1, holdout metadata | CR03/04, honest negative/positive results; independent holdout untouched until freeze | Duyệt target scope English/use case, holdout và stopping rules |
| P3 Robustness and generalization | Paired editing/length/temporal analysis; DANN only controlled optional | P2 signal, extra labels | OP01–03 where justified; worst-group và coverage; không claim unknown Vietnamese support | Duyệt augmentation/API/download riêng nếu cần |
| P4 Reproducibility, engineering and documentation | Lock environment, pure imports/config paths, artifact linkage, model/data cards | Bắt đầu manifest từ P0; hoàn thiện sau P2/P3 | Recompute table từ scores; checkpoint round-trip; minimal end-to-end documented run | Duyệt phần được public, quyền phân phối data/weights, personal contribution statement |
| P5 Optional extensions | Full fine-tune/LoRA efficiency hoặc frozen-LM hybrid/watermark demo nếu RQ yêu cầu | P0–P4 core hoàn tất | Chỉ extension có explicit question và baseline; không đổi scope để săn metric | Duyệt new compute/access và relevance |

Go/no-go sau P0: nếu không recover provenance/licenses, dùng licensed public benchmark subset sau approval; không claim current results. Sau P1: nếu char/LR đã ngang encoder, giữ simpler candidate và nghiên cứu failure modes. Sau P2: nếu FPR budget/recall không transport, kết luận no-go deployment và giữ research/toolkit portfolio; không cố “cứu” bằng model lớn hơn. Chuyển workflow pivot khi partner xác nhận process data + decision need, rồi thiết kế dataset/evaluation mới; current origin labels không tái sử dụng làm violation labels.

Minimum viable roadmap là P0 → CR01 → CR02 → CR03, rồi quyết định có CR04/OP01 hay không. Không cần hoàn thành mọi optional experiment để có portfolio trung thực.

## 16. Personal Learning Roadmap

Đây là knowledge checklist theo dự án, không đánh giá năng lực từ source code hay mức AI hỗ trợ.

| Giai đoạn | Cần hiểu | Bài tập tự làm / self-check |
|---|---|---|
| Trước implementation | Label ontology, train/validation/calibration/test, grouped split, tokenization/masks/CLS, LoRA freezing, autograd/GRL | Tự vẽ data flow bằng IDs; viết chain-rule dẫn ra −λα∇Ld; tính head params; giải thích vì sao target text dùng trong DA nhưng không phải unseen test |
| Trước experiments | Optimizer vs microbatch, accumulation remainder, AMP, checkpoint identity, baselines | Tính tay 5 microbatches/accum=2 có 3 updates; so loss scaling batch cuối; enumerate expected trainable names; thiết kế một contrast chỉ đổi một biến |
| Trước interpretation | Base rate/PPV, ROC/PR, macro vs weighted F1, threshold transport, calibration, CI và sample size | Tính ví dụ 1%/10% prevalence; tạo ROC vài scores có ties; giải thích “zero FP” không là “zero risk”; bootstrap theo original document |
| Trước interviews | Domain adaptation vs DG, negative transfer, data leakage vs legitimate descriptive test analysis, reproducibility, scope claims | Thuyết trình 5 phút về một negative result; bảo vệ vì sao bỏ DANN hoặc giữ LR; trình bày một failure không đổ lỗi chung cho model |

Reading sequence: L11 để hiểu DANN; E3/E5 để đối chiếu toán/code; L1/L3/L6 về evaluation; L4/L5 về mixed/process labels; L2/L8 về likelihood controls; L9/C2PA khi có pipeline access. Tự tái lập một toy metric/gradient trước khi dùng library result là cách kiểm chứng hiểu biết tốt hơn thêm nhiều thuật ngữ vào CV.

## 17. CV and Portfolio Readiness

**Repository capabilities có thể mô tả hiện nay:** codebase hỗ trợ transformer classification với ba backbone configurations, LoRA và GRL/domain head; có 12 configured runs, TF-IDF/LR/LightGBM scripts và error-analysis utilities. Có historical submission/plot artifacts. Nói rõ “configured/implemented in repository”, chưa nói “verified 12 experiments”.

**Personal contributions cần bạn xác nhận:** bạn tự thiết kế/viết/debug phần nào, thay đổi nào do collaborator/AI hỗ trợ, bạn trực tiếp chạy run nào và có thể giải thích những quyết định nào. Audit không suy đoán ownership hoặc năng lực từ code. Chỉ dùng động từ “designed/implemented/evaluated” cho phần bạn xác nhận đóng góp.

**Claims tương lai cần evidence:** đạt X macro-F1/TPR tại Y FPR trên dataset/version/split xác định; giảm trainable params/VRAM/time so full fine-tuning với measurement; DANN cải thiện held-out target trên paired seeds; robust trên unseen generators hoặc Vietnamese với independent tests. Kèm sample counts, uncertainty và threat model.

**Chưa nên dùng:** “SOTA”, “detect any AI text”, “production-ready”, “99% accurate”, “giảm VRAM X%” chưa đo, “generalization improved by DANN” từ adapted dev, “12 ablations proved architecture superiority”, “detect plagiarism/cheating”. Không dùng paper metrics như project metrics.

Portfolio hợp lý sau P2: README bắt đầu bằng research question và label scope; một reproducible baseline comparison, một fixed-threshold shift table, một leakage diagnostic, một negative result, error examples đúng quyền sử dụng. Với AI/ML/NLP Engineer Intern, execution/reproducibility quan trọng; AI Research Intern cần hypotheses, controls, uncertainty và limitations. Project tốt không bắt buộc có architecture novelty.

## 18. Unresolved Questions and Human Decisions

### 18.1 Evidence chưa có

1. Local không phải checkout remote; chưa có branch history, uncommitted implementation changes hoặc local experiment artifacts để đối chiếu. Báo cáo này không chứng nhận một private/local variant chưa thấy.
2. Drive datasets có quyền gì, version/hash nào, actual counts, original IDs/prompts/groups và generator timestamps? Hai recipes nào đã tạo file dùng từng run?
3. `Báo_cáo.pdf` chưa đọc được; PNG metrics chưa visual-inspect, CSV chưa validate toàn bộ, checkpoints không present trong inspected remote directory. Có W&B export/run logs/prediction scores/config manifests không?
4. Historical run IDs khác current IDs; code revision và model/tokenizer versions của từng run là gì? Tip metadata có, full commit history/diffs chưa audit.
5. Chưa có runtime environment/hardware budget; chưa chạy import/forward/test, không có VRAM/runtime estimates. Python PDF libraries thiếu, không cài theo giới hạn thao tác.
6. Literature cập nhật truy cập được nhưng không exhaustive. Một số sources chỉ abstract/metadata; TrustCom status chưa đối chiếu proceedings; licenses underlying datasets/weights còn mở. Không có independent prospective deployment efficacy hay market adoption evidence đủ cho generic claims.

### 18.2 Quyết định cần người dùng phê duyệt trước bước tiếp theo

- Chọn B→C với phạm vi **English research/corpus triage, fixed-threshold generalization**, hay dừng ở evaluation toolkit. Đây là ưu tiên đề xuất; không mặc định thành quyền sửa code.
- Cấp data/manifest hoặc đường dẫn checkout đúng; xác nhận quyền truy cập/reuse và phần có thể công khai. Không cần public private data để xác minh ownership.
- Duyệt P0 implementation và correctness checks trước mọi training; sau đó chọn một backbone và compute/time budget cho P1. Training/API/data downloads cần phê duyệt riêng.
- Chọn FPR/recall/review workload budget và target-label policy; không áp policy academic sanctions từ binary origin score.
- Xác nhận đóng góp cá nhân để viết CV claims; quyết định có cần audit sâu PDF/history/checkpoints khi môi trường đọc phù hợp được cung cấp.

Bước kiểm chứng rẻ nhất tiếp theo là **recover dataset manifest + split/group overlap và kiểm tra threshold provenance**, trước chạy bất kỳ model mới. Nếu không recover được lineage, dừng diễn giải historical metrics và chuyển sang một licensed benchmark protocol nhỏ, không kết luận detector của dự án tốt hoặc kém từ filenames.

Audit đã hoàn tất trong phạm vi quan sát được; các giới hạn trên là missing evidence, không phải kết quả thí nghiệm âm tính. Chỉ báo cáo này được tạo trong workspace; không implementation, training, paid API, dependency installation hoặc data modification.
