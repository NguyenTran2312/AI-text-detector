# RAID: phân tích lỗi và kế hoạch cải thiện

Ngày: **2026-12-13**. Phạm vi: English, binary Human/AI, giữ mục đích sử dụng đã chốt. **Chỉ phân tích và đề xuất**; không training, inference mới, tìm/đổi threshold hoặc thay checkpoint/UI.

## 1. Vì sao FPR lên 46%?

**Bằng chứng mạnh nhất là distribution shift theo domain/style và khả năng phân biệt chưa tổng quát hóa tốt.** Cutoff được chọn trên SemEval không bảo đảm cùng FPR trên RAID. Chưa có controlled ablation để quy nguyên nhân cho một đặc điểm ngôn ngữ hoặc thành phần model riêng.

- Trong 8.000 Human, **3.682 bị báo AI: FPR 46,025%**. Trong 8.000 AI, phát hiện 5.267: **recall 65,8375%**. AUROC toàn bộ **0,6872**.
- Với cùng checkpoint/cutoff, saved SemEval calibration có FPR **4,93%**, recall **95,87%**. Median Human score ở đó **0,0150**, nhưng trên RAID books **0,9950**, news **0,9827**, wiki **0,9846**. Đây là dịch chuyển score rất lớn; score không phải xác suất nguồn gốc AI đã được kiểm định cho mọi domain.
- **55,84% false positives có score ≥0,99**; không mẫu nào cách cutoff dưới 0,00001. Sai khác làm tròn không giải thích được kết quả này.
- Không chỉ là cutoff bị lệch: AUROC trong wiki gần ngẫu nhiên, books/news cũng thấp. Một phép đổi threshold đơn điệu không sửa được ranking đó. Poetry lại có ranking khá hơn nhưng recall thấp tại cutoff đang khóa: các domain có kiểu thất bại khác nhau.
- Không chỉ do cắt văn bản: nhóm **không truncated vẫn FPR 45,09%**. Không có cơ sở hứa tăng context sẽ giải quyết chính.

Độ tin cậy: **cao** với mô tả lỗi trên cohort đã đo; **vừa** với giả thuyết model phụ thuộc style; chưa chứng minh quan hệ nhân quả hoặc hiệu quả của biện pháp cải thiện.

## 2. Phạm vi và evidence

Phân tích lại `scores.jsonl` đã lưu, join một–một với metadata trong `sample.jsonl`; prediction phải bằng `score >= 0.969521701335907`. Checkpoint hiện tại: **B-seed44, epoch2**, RoBERTa-base LoRA; inference FP32, max_len256. Không xem SemEval final-test trong lượt phân tích này.

RAID probe: 16.000 mẫu clean từ public labeled `train_none.csv`, cân bằng Human/AI và gần đều tám domain; 11 generators, 722–730 AI/generator. Không phải official hidden-test, không gồm attacks, không đại diện tỷ lệ AI ngoài thực tế. Precision 58,86% phụ thuộc tỷ lệ AI 50% do thiết kế mẫu.

Kết quả gốc và cách chọn cohort nằm trong [RAID_CLEAN_EXTERNAL_EVALUATION.md](RAID_CLEAN_EXTERNAL_EVALUATION.md). Overlap đã kiểm tra normalized exact text với SemEval train/validation/calibration; chưa chứng minh sạch semantic/near duplicates hay backbone pretraining contamination.

Artifacts tương đối với `../AI-text-detector/outputs/runs/`:

| Evidence | Đường dẫn |
| --- | --- |
| Scores, text, protocol, kết quả gốc | `raid-clean-frozen-20261213/{scores.jsonl,sample.jsonl,protocol.json,results.json}` |
| Phân tích và script tái lập | `raid-error-analysis-20261213/{analysis.json,analyze.py,analyze.log}` |
| Matrix chi tiết | `raid-error-analysis-20261213/generator_domain_recall.csv` |
| Mẫu rà soát, prefix thực sự model đọc | `raid-error-analysis-20261213/review_cases.jsonl` |
| Kiểm tra độc lập invariants/package/UI | `raid-error-analysis-20261213/verification.json` |

Script chỉ tokenizes bằng tokenizer local để lấy độ dài/prefix, không nạp model để dự đoán. Kiểm tra fingerprint bảo vệ artifacts gốc; không công bố hash/ID trong giao diện hay bản diễn giải này.

## 3. Lỗi theo domain

Các cột phần trăm dùng đúng mẫu số: FPR = FP/Human; recall = TP/AI. AUROC dùng continuous scores, không hard labels.

| Domain | Human / AI | FP | FPR | Recall AI | AUROC | Median Human score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| abstracts | 1.009 / 1.009 | 2 | **0,20%** | 91,48% | 0,9926 | 0,0050 |
| books | 1.008 / 1.008 | 892 | **88,49%** | 83,23% | 0,5946 | 0,9950 |
| news | 1.008 / 1.008 | 758 | **75,20%** | 65,08% | 0,5717 | 0,9827 |
| poetry | 1.008 / 1.008 | 10 | **0,99%** | **10,91%** | 0,8099 | 0,0263 |
| recipes | 1.008 / 1.008 | 605 | **60,02%** | 68,25% | 0,5517 | 0,9774 |
| reddit | 1.008 / 1.008 | 300 | **29,76%** | 68,95% | 0,7329 | 0,8570 |
| reviews | 943 / 943 | 500 | **53,02%** | 80,81% | 0,7686 | 0,9737 |
| wiki | 1.008 / 1.008 | 615 | **61,01%** | 58,93% | **0,5005** | 0,9846 |

Books/news đóng góp **1.650/3.682 = 44,81%** tổng FP. Poetry có **898/2.733 = 32,86%** tổng false negatives. Không thể chỉ báo FPR trung bình rồi bỏ qua việc gần như không bắt được AI poetry.

Tên domain trùng không đồng nghĩa cùng distribution: train có Wikipedia nhưng RAID wiki vẫn thất bại. Arxiv–abstracts và wikihow–recipes chỉ có liên quan nội dung, không phải hai cặp dataset tương đương.

### Độ dài và truncation

| Nhóm | Human / AI | FPR | Recall AI |
| --- | ---: | ---: | ---: |
| Không truncated | 2.395 / 3.207 | 45,09% | 71,00% |
| Truncated | 5.605 / 4.793 | 46,42% | 62,38% |

64,99% tổng cohort bị cắt. Hai nhóm khác domain/generator nên chênh lệch này **không phải causal effect** của truncation. Khi chuẩn hóa Human theo hai bins độ dài chung 128–256 và 257–511 tokens, FPR books/news vẫn khoảng **89,17%/83,73%**, so với abstracts **0,20%**; coverage lần lượt 69,35%/67,36% Human của chúng. Kiểm soát thô này chỉ bác bỏ cách giải thích “chỉ khác độ dài”, không xác định được nguyên nhân còn lại.

## 4. Lỗi theo generator

**Human không có generator AI**, vì vậy không có FPR riêng cho MPT/GPT-4 theo nghĩa thống kê hợp lệ. Dùng recall/FNR trên AI; để so ranking, so mỗi generator với cùng Human pool trong từng domain rồi lấy trung bình tám domain.

| Generator theo metadata RAID | AI n | Recall | Recall chuẩn hóa đều domain | Mean within-domain AUROC |
| --- | ---: | ---: | ---: | ---: |
| chatgpt | 730 | **88,90%** | 88,99% | 0,9106 |
| cohere | 730 | 53,70% | 53,84% | 0,5773 |
| cohere-chat | 730 | 72,74% | 72,84% | 0,7498 |
| gpt2 | 730 | 56,16% | 56,27% | 0,5722 |
| gpt3 | 730 | 70,96% | 71,18% | 0,7053 |
| gpt4 | 730 | 78,36% | 78,46% | 0,7764 |
| llama-chat | 730 | 81,78% | 81,91% | 0,8206 |
| mistral | 724 | **41,57%** | 41,60% | 0,4982 |
| mistral-chat | 722 | 80,89% | 81,04% | 0,8260 |
| mpt | 722 | **27,56%** | 27,61% | **0,4035** |
| mpt-chat | 722 | 71,19% | 71,36% | 0,7508 |

Chuẩn hóa domain gần như không đổi khoảng cách. Nhưng đây không phải paired randomized comparison: source prompts, generation instructions, decoding và độ dài vẫn có thể khác. “Cohere” đã có trong SemEval train nhưng recall RAID vẫn thấp; cùng tên family không xác nhận cùng version/generation pipeline. Không thể quy mọi lỗi cho unseen generators.

Một số interactions tại **cutoff cũ**, không tối ưu lại:

- ChatGPT: books/news **100%** recall nhưng poetry chỉ **21,74%**.
- GPT-4: news **94,57%**, wiki **58,70%**, poetry **7,61%**.
- Cohere: abstracts **96,74%**, news **29,35%**, poetry **1,09%**.
- MPT: abstracts **42,86%**, recipes **15,38%**, poetry **3,30%**.
- Mistral vs mistral-chat: wiki **25,27% vs 68,13%**. Không suy ra chat tuning là nguyên nhân độc lập.

Cells có khoảng 85–92 AI; các chênh lệch nhỏ cần uncertainty, không dùng để xếp hạng tuyệt đối generator. Full matrix ở CSV nêu trên.

## 5. Rà soát văn bản: điều biết và điều chưa biết

Đã rà soát prefix của **48 mẫu**: mỗi domain hai FP, hai FN (xa/gần cutoff) và một TN/TP đối chứng gần độ dài 256. Đây là chọn mẫu chẩn đoán có chủ đích, **không dùng để ước lượng tần suất đặc điểm**.

| Quan sát trên các mẫu cụ thể | Diễn giải thận trọng |
| --- | --- |
| Human books là plot summary; Human news là tin kinh tế có số liệu/quotes; Human wiki là đoạn giải thích định nghĩa. Một số score trên 0,999. | Văn phong trôi chảy, giải thích có cấu trúc là hard negatives đáng bổ sung. Chưa chứng minh model dùng đúng các cues đó. |
| Human news 210 tokens, recipe 249 tokens, reddit synopsis 177 tokens, wiki 205 tokens vẫn báo AI rất cao. | Có FP rõ rệt ngay khi đọc toàn bộ đầu vào. |
| AI MPT/Mistral bỏ sót có run-on sentences, lặp/đứt mạch, nội dung không sát genre; AI Cohere Reddit là lời kể ngôi thứ nhất. | Cần AI hard positives đa dạng, không đồng nhất “AI” với prose chỉnh chu/chat response. |
| Poetry có AI Cohere ngắn 69 tokens vẫn bị bỏ sót; Human gắn domain poetry có một truyện cười dạng prose. | Domain là nhãn thô, cần audit style/provenance. Truyện cười không chứng minh nhãn Human sai; không tự relabel/xóa mẫu khó. |
| Human TN books cũng là plot summary; Human FP Reddit gần cutoff là kể chuyện cá nhân. | Có phản ví dụ với “summary = AI” hoặc “ngôi thứ nhất = Human”. Không viết rule sửa nhãn dựa vào ví dụ. |

Đặc điểm HTML, encoding lỗi, URL/citations và format cần được đo trên development data cân đối hai lớp. Không clean riêng một label/domain, không sửa text benchmark sau khi xem lỗi. Chưa có attention attribution/counterfactual evidence; không gọi các pattern trên là nguyên nhân đã chứng minh.

## 6. Đối chiếu training/code hiện tại

Train hiện có **19.998 mẫu: Human 10.525, AI 9.473**. Không phải mất cân bằng toàn cục nghiêng về AI.

| SemEval source | Human | AI |
| --- | ---: | ---: |
| arxiv | 2.566 | 2.000 |
| peerread | 351 | 1.605 |
| reddit | 2.651 | 2.058 |
| wikihow | 2.558 | 1.989 |
| wikipedia | 2.399 | 1.821 |

AI train: dolly 2.469, davinci 2.418, chatGPT 2.351, cohere 2.235. Books/news/poetry/recipes/reviews không có như explicit train domains.

- **B đã xử lý domain–label association bằng weighting**, giữ empirical marginals: [src/weighting.py:14](../../src/weighting.py#L14), công thức dòng 40–47. Không đề xuất “cân bằng domain×label” lần nữa như kỹ thuật chưa làm. Weighting không tạo thêm style/domain/generator chưa có trong train.
- Train checkpoint selection dùng macro-F1 ở hard decision 0,5: [src/train.py:297](../../src/train.py#L297). Serving chọn arm theo trung bình validation macro-F1 rồi seed có metric cao nhất: [src/serving_bundle.py:23](../../src/serving_bundle.py#L23), [configs/serving_candidates.semeval2024.json:3](../../configs/serving_candidates.semeval2024.json#L3). Quy tắc có provenance, nhưng **không trực tiếp tối ưu recall trong operating regime FPR thấp**. Chưa biết thay selection sẽ cải thiện bao nhiêu; không chọn lại checkpoint bằng RAID.
- Giữ RoBERTa/LoRA làm controlled reference. Chưa có bằng chứng phải tăng backbone/rank, bật DANN hay full fine-tuning. DANN hiện bị chặn trong pipeline; không coi là tính năng triển khai sẵn.

## 7. Kế hoạch đề xuất, chưa thực hiện

### P0 — Chốt protocol và bảo vệ đánh giá độc lập trước mọi training

**16.000 mẫu này nay là diagnostic benchmark đã được nhìn thấy khi thiết kế cải thiện.** Lần đo sau vẫn hữu ích để theo dõi regression, nhưng không còn là bằng chứng final generalization độc lập cho hướng được thiết kế từ nó.

Audit metadata/fingerprints trên raw clean, không score các records còn lại:

| Domain | Eligible Human source families chưa thuộc probe |
| --- | ---: |
| abstracts | 315 |
| books | 341 |
| news | 308 |
| poetry | 318 |
| recipes | 321 |
| reddit | 337 |
| reviews | **0** |
| wiki | 331 |

13.371 raw source families, probe đã chạm 11.056; chỉ còn **2.271 eligible Human families** ngoài probe. Đây là capacity thô trước near-duplicate screening, không phải split được tạo sẵn. Cần nguồn Human reviews mới hoặc một external/official hidden evaluation khác nếu muốn final test đủ tám domain. Không chia ngẫu nhiên lại 16.000 rows rồi gọi là blind test.

Đề xuất reserve các family chưa score **trước khi** dùng thêm dữ liệu; group Human + mọi AI generator/decoding/attack của cùng source/prompt/document, cộng cross-family near-duplicate links. Chia rõ train / development validation / independent calibration / final holdout. Giữ nguyên SemEval split cũ cho regression; không chuyển calibration/test cũ vào train. Khóa manifest, text/license/version, exclusions, seed và train budgets. Raw/source IDs chỉ phục vụ provenance nội bộ, không làm model features.

**Hoàn thành P0 khi:** không có group overlap; cả hai labels có support cho domains dùng để fit; báo được cell counts/lengths; xác định rõ nguồn reviews và holdout còn đủ để đo. Với ~300 Human/domain, FPR5% có uncertainty đáng kể; không tuyên bố bảo đảm từng domain từ point estimate nhỏ. Không dùng probe đã đọc làm nguồn chọn threshold.

### P1 — Ablation dữ liệu trước thay architecture

Hướng ưu tiên: **đa dạng Human và AI theo style/domain, có đối chứng hai lớp**, thay vì chỉ thêm Human khó. Human prose chỉnh chu phải đi cùng AI cùng task/domain; AI thơ, informal, repetitive/continuation cũng cần Human đối chứng phù hợp. Tránh tạo shortcut mới kiểu “nguồn bổ sung = Human”. Giữ nguyên text hoặc áp dụng cùng một preprocessing policy cho cả hai labels.

| ID | Câu hỏi và thay đổi duy nhất chính | Controls / metric / go–no-go |
| --- | --- | --- |
| E0 | Frozen checkpoint hiện tại trên development/holdout mới sau khi khóa protocol | Không training; threshold cũ. Reference cho domain FPR/recall, AUROC và length bins. Chưa chạy. |
| E1 | SemEval-only: thêm kiểm soát **length×label trong domain** so với B hiện tại | Không thêm records mới; weights chỉ tính train. Cùng init/LoRA/batch/optimizer/updates và seed42. Kiểm tra weight extremes/effective sample size. Có thể rẻ hơn nhưng không cung cấp thiếu genre; không kỳ vọng tự giải quyết books/poetry. |
| E2 | Training đa dạng có matching domain/style/length và nguồn gốc hai lớp | So B reference retrain cùng budget; pilot cùng số records/optimizer updates để tách data quality khỏi “train lâu hơn”. Hold out ít nhất một generator family trong development; mọi source family của nó vẫn tuân thủ grouping. Giữ architecture cũ. |

Đây là **pilot seed42**, chưa có kết quả. Chỉ thêm seed43/44 khi validation cho thấy lợi ích nhất quán qua nhiều domain và không đổi FPR lấy recall sụp đổ. Có thể dừng E1 nếu coverage/weights quá thưa. E2 là đề xuất mở rộng **training data**, cần người dùng duyệt nguồn/quy mô; không thay target English Human/AI đã chốt.

### P2 — Selection, calibration và comparison công bằng

- Với candidate mới, chọn checkpoint/config trên **development validation**, ưu tiên domain-macro recall ở operating FPR5% và worst-domain behavior; kèm domain-macro AUROC để phát hiện ranking yếu. Ngưỡng khảo sát trong validation chỉ phục vụ model selection, không là deployed threshold và không sử dụng current RAID probe. Nếu validation nhỏ, dùng inner grouped folds/cross-fitting thay vì báo score in-sample như final evidence.
- Sau khi khóa candidate, dùng **calibration độc lập mới** để chọn một global threshold theo FPR budget5%, rồi đóng băng. Đây là bước tương lai cần duyệt; **ngưỡng hiện tại vẫn giữ nguyên**. Không fit theo domain labels chỉ sẵn ở benchmark nếu deployment không biết domain.
- Checkpoint mới có score scale khác: áp cutoff cũ là kiểm tra drop-in phụ, không phải sole fair comparison. So chính theo cùng threshold-selection algorithm/budget nhưng calibration riêng, không dùng final-test labels để chỉnh.
- Final evaluation chỉ sau freeze: overall/per-domain FPR và recall, worst domain, per-generator recall, AUROC/AP, source-family clustered bootstrap CI; paired comparison trên cùng holdout. Ba seeds báo mean và độ biến động, không chọn seed tốt nhất bằng holdout. Báo riêng uncertainty từ data sampling và seed.
- Chưa chốt **recall floor** cho demo. Phải đặt trước training theo yêu cầu sản phẩm; model dự đoán toàn Human không đạt chỉ vì FPR thấp. Go khi cải thiện trade-off trên validation/independent evaluation so reference, không chỉ một average metric. Không chứng minh hiệu quả thực tế chỉ bằng correctness tests.

Modules nếu sau này triển khai: data grouping/manifests (`src/data.py`, `src/pipeline.py`); train-only weighting (`src/weighting.py`); selection contract/config (`src/train.py`, `src/contracts.py`, `configs/config.py`, `src/serving_bundle.py`); metric/reporting (`src/evaluate.py`, `src/error_analysis.py`). Tests cần xác minh split grouping, no calibration/test access trong fit/selection, score-based AUC, threshold binding và reproducible manifests. Chưa sửa module nào.

### P3 — Context ablation, chỉ sau dữ liệu

Nếu còn lỗi tập trung ở đoạn bị cắt, so **256 vs 512 tokens** sau kiểm tra backbone limits/hardware; hoặc một window aggregation rule định trước trên validation. Cùng dữ liệu/updates/init, báo cả chi phí inference và effective tokens; giảm batch phải giữ effective batch nếu khả thi. Bất kỳ thay đổi inference nào tạo candidate mới, cần calibration độc lập lại. Không coi đây là ưu tiên đầu vì FPR không truncated đã 45,09%. Không ước tính VRAM/runtime khi chưa đo; không bật model lớn/DANN chỉ vì kết quả RAID thấp.

**Thứ tự phụ thuộc:** P0 → E0 → E1/E2 pilot → selection/calibration độc lập → final evaluation → context nếu còn bằng chứng. Nếu chưa có quyền thêm train data, chỉ làm nhánh E1 và báo rõ giới hạn coverage; không hứa broad-domain FPR≤5% từ SemEval-only weighting.

## 8. Nguồn và giới hạn kết luận

- [Dugan et al., RAID, ACL 2024, tháng 8](https://aclanthology.org/2024.acl-long.674/), DOI 10.18653/v1/2024.acl-long.674. Peer-reviewed; đã truy cập full PDF/Appendix E và official metadata. Books là plot summaries; prompt/generation setup khác giữa một số model groups. Vì vậy không đồng nhất domain books với tiểu thuyết nguyên bản hoặc attribution generator với ảnh hưởng architecture thuần túy. [Full text](https://aclanthology.org/2024.acl-long.674.pdf).
- [Official RAID evaluator](https://github.com/liamdugan/raid/blob/main/raid/evaluate.py), technical source code, truy cập 2026-12-13: mặc định per-domain threshold tuning trên Human. **Không chạy evaluator đó để fit cutoff**; kết quả frozen-threshold này không phải trực tiếp comparable leaderboard recall@target-FPR.

Các con số trong báo cáo là đo lại artifacts cục bộ, không lấy từ paper. RAID clean giúp chỉ ra failure distribution/generator, chưa đánh giá attacks, model upgrades mới, mixed authorship, tiếng Việt hay triển khai ngoài thực tế. Chưa xác minh lại Human authorship từng bản gốc ngoài dataset labels. Pattern từ 48 cases không phải lời giải thích nhân quả.

**Quyết định cần trước lượt training tiếp theo:** cho phép mở rộng train data hay giữ SemEval-only; nguồn review/holdout độc lập và quyền sử dụng; recall tối thiểu; compute budget. Bước rẻ nhất tiếp theo là thiết kế/khóa split manifest mới và cell inventory theo P0, trước khi tải thêm hoặc training. Báo cáo này không cấp quyền triển khai các bước đó.
