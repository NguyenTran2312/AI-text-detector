# RAID clean — đánh giá ngoài với threshold cố định

Ngày chốt nguồn: **2026-12-13**. Trạng thái: **đã hoàn tất**. Đánh giá xong và
kiểm tra độc lập confusion matrix **trước khi sửa UI** theo yêu cầu người dùng.

**Kết luận chính:** checkpoint/ngưỡng hiện tại chưa tổng quát hóa tốt trên probe
RAID clean này. FPR **46,03%**, recall AI **65,84%**. Không thể xem kết quả SemEval
hoặc calibration FPR5% là bảo đảm độ tin cậy trên dữ liệu ngoài.

## Phạm vi đã chốt

- Người dùng chọn **16.000 mẫu clean phân tầng**, không chạy toàn bộ RAID/attacks.
- Dùng nguyên checkpoint B-seed44 và threshold **0.969521701335907**; CUDA FP32,
  batch32, max_len256, preprocessing/inference hiện có. Không training/calibration
  hoặc chọn cấu hình bằng RAID.
- Nguồn: official `train_none.csv`, 801.662.741 bytes theo HTTP metadata. Tên split
  gốc là train nhưng **chỉ dùng làm external evaluation** cho detector này.
- RAID-test chính thức ẩn nhãn, không thể tự tính confusion matrix bằng file đó.
  Lượt này không phải hidden-test submission hoặc điểm leaderboard.

## Thiết kế trước khi xem predictions

1. Kiểm tra schema/nhãn/metadata và inventories trên toàn file clean. Chỉ `attack=none`,
   8 domain tiếng Anh; `model=human` → 0, các generator khác → 1.
2. Kiểm tra overlap với **SemEval train/validation/calibration** đã dùng. Chuẩn hóa
   NFKC/casefold/whitespace chỉ cho fingerprints: không thay text đưa vào model.
   Nếu một RAID source family trùng xác nhận được, bỏ cả family khỏi eligible pool.
3. Loại malformed records, contradictory normalized labels và normalized duplicates
   theo priority cố định seed42, trước khi có score. Báo số lượng bị loại.
4. Chọn 8.000 Human + 8.000 AI, domain quotas giống nhau giữa hai lớp; chia đều
   tối đa theo capacity, không lấy lại mẫu. AI cân bằng generator rồi decoding/
   repetition config, tối đa một AI record mỗi source family. Khi cell quá thưa,
   fallback score-blind trong cùng domain, ưu tiên generator còn thiếu quota.
5. Lưu protocol/cohort trước khi scoring. Gửi text gốc vào scorer, không label,
   generator hoặc domain. Áp dụng cutoff đã khóa, không gọi thuật toán fit threshold.

Kiểm tra overlap này không chứng minh không có semantic/near duplicates, shared
source không nhận ra qua text, hoặc contamination từ pretraining của backbone.
Một số domain/generator có thể giống SemEval; đây không phải controlled unseen-
generator experiment hay bằng chứng mọi mẫu đều out-of-domain.

## Kết quả

Data integrity/cohort đã xác minh trước scoring:

- Raw clean file: **467.985 rows**, không có malformed record bị loại trong lượt scan.
- Có **5 normalized-text matches**, thuộc **5 source families** trùng với dữ liệu
  SemEval train/validation/calibration. Loại toàn bộ **175 rows** của các family đó.
- Loại thêm **2.025 normalized duplicates**; còn **465.785 eligible rows**.
  Không ghi nhận nhóm normalized text có conflicting labels cần loại.
- Cohort **16.000** gồm **8.000 Human + 8.000 AI**, mỗi lớp đều 8.000 source families
  riêng. Một family có thể có cả Human và AI; không lấy lặp nhiều AI cùng family.
- AI trải đều **11 generators**, 722–730 mẫu/generator. Config-cell quotas đạt đúng
  kế hoạch, không cần fallback vì thiếu cell sau bước chọn mẫu.

| Domain | Human | AI |
| --- | ---: | ---: |
| abstracts | 1.009 | 1.009 |
| books | 1.008 | 1.008 |
| news | 1.008 | 1.008 |
| poetry | 1.008 | 1.008 |
| recipes | 1.008 | 1.008 |
| reddit | 1.008 | 1.008 |
| reviews | 943 | 943 |
| wiki | 1.008 | 1.008 |

### Metrics tại threshold cũ

| Metric | Kết quả |
| --- | ---: |
| FPR trên Human | **46,025%** (3.682 / 8.000) |
| Recall AI | **65,8375%** (5.267 / 8.000) |
| Precision AI | **58,8557%** |
| Accuracy | **59,9063%** |
| Macro-F1 | **59,7647%** |
| AI-F1 | **62,1512%** |
| ROC-AUC | **0,687244** |
| Average precision (AP, tóm tắt đường precision–recall) | **0,726203** |
| FPR 95% Wilson CI | 44,935%–47,119% |
| Recall 95% Wilson CI | 64,791%–66,869% |

Confusion matrix (hàng true Human/AI; cột predicted Human/AI):

| | Predicted Human | Predicted AI |
| --- | ---: | ---: |
| True Human | 4.318 | **3.682** |
| True AI | **2.733** | 5.267 |

Đã join predictions với truth từ cohort theo record và đếm lại độc lập,
kiểm tra mọi prediction bằng đúng cutoff đã khóa; kết quả khớp report.
Khoảng tin cậy mô tả probe, không là bảo đảm performance của population thực tế.

### Theo domain

| Domain | FPR Human | Recall AI | Precision AI | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| abstracts | 0,20% | 91,48% | 99,78% | 95,63% |
| books | **88,49%** | 83,23% | 48,47% | 39,60% |
| news | **75,20%** | 65,08% | 46,39% | 42,61% |
| poetry | 0,99% | **10,91%** | 91,67% | 44,12% |
| recipes | 60,02% | 68,25% | 53,21% | 53,18% |
| reddit | 29,76% | 68,95% | 69,85% | 69,59% |
| reviews | 53,02% | 80,81% | 60,38% | 62,83% |
| wiki | 61,01% | 58,93% | 49,13% | 48,45% |

Average che giấu failures lớn: abstracts khá tốt, nhưng books/news báo nhầm
rất cao; poetry ít báo nhầm nhưng bỏ sót đa số AI. Các khác biệt này phù hợp với
vấn đề generalization, chưa đủ chứng minh một nguyên nhân cụ thể.

### Theo generator (chỉ recall AI)

| Generator | n AI | Recall |
| --- | ---: | ---: |
| chatgpt | 730 | 88,90% |
| cohere | 730 | 53,70% |
| cohere-chat | 730 | 72,74% |
| gpt2 | 730 | 56,16% |
| gpt3 | 730 | 70,96% |
| gpt4 | 730 | 78,36% |
| llama-chat | 730 | 81,78% |
| mistral | 724 | 41,57% |
| mistral-chat | 722 | 80,89% |
| mpt | 722 | 27,56% |
| mpt-chat | 722 | 71,19% |

**10.398/16.000 (64,99%)** văn bản bị truncate ở max_len256. Vì vậy đây là kết quả
của deployment window hiện tại, không phải phân tích full document. GPU scoring
đạt 16.000 rows trong khoảng 248,8 giây theo progress log; không coi đây là SLO.
Breakdowns decoding/repetition/truncation/length được lưu trong results.json.

Không chỉnh threshold, chọn checkpoint khác hoặc train lại sau khi thấy RAID.
RAID clean được tải xong, cohort đóng băng và script scoring hoàn thành trước
bất kỳ thay đổi UI. UI baseline được kiểm tra trong script trước/sau scoring.

Metrics chính: FPR Human, recall AI, precision AI, AI-F1, macro-F1, accuracy,
ROC-AUC và average precision. Bổ sung domain/generator breakdown, truncation và
text-length analysis. Một số generator-only subgroup không có Human nên FPR/
precision ở đó không được diễn giải như metric có đủ hai lớp.

## Diễn giải và giới hạn

- Precision/PR-AUC/accuracy của probe có **AI prevalence 50%**, không phải precision
  trên ứng dụng thực tế hoặc toàn corpus RAID.
- Max_len256 có thể cắt nhiều văn bản RAID; kết quả đánh giá đúng deployment
  window hiện tại, không chứng minh đã phân tích toàn văn bản.
- Clean probe chưa kiểm tra adversarial robustness, translation hoặc mọi generator
  hiện hành. Không suy ra “detector tốt” chỉ từ một average metric.
- Official evaluation có thể tìm ngưỡng theo domain để đạt target FPR trên RAID.
  Lượt này giữ nguyên ngưỡng SemEval, vì vậy không so trực tiếp với leaderboard.
- ROC-based diagnostic metrics không phải ngưỡng được đề xuất cho deployment.
- Sửa UI sau lượt chạy này chỉ thay cách trình bày; nhãn vẫn do API theo rule
  cũ quyết định, không chỉnh để làm RAID metrics đẹp hơn. Nhãn Human/AI trên web
  phải được hiểu là dự đoán có thể sai, đặc biệt với failures vừa quan sát.

## Nguồn đã truy cập

- [RAID repository/README](https://github.com/liamdugan/raid): domains, downloads,
  split labels, public evaluation usage và submission workflow.
- [Dataset card](https://huggingface.co/datasets/liamdugan/raid/blob/main/README.md):
  schema, nhãn, domains; card khai báo MIT. Dữ liệu không được đưa vào web hoặc
  phân phối lại qua app trong lượt này.
- [Official evaluation code](https://github.com/liamdugan/raid/blob/main/raid/evaluate.py):
  phân biệt việc fit per-domain thresholds của official protocol với frozen cutoff.
- [Dugan et al., ACL 2024](https://aclanthology.org/2024.acl-long.674/): nguồn paper
  peer-reviewed; xác minh metadata/abstract, không coi mọi tuyên bố vendor là evidence.

Evidence nội bộ: `AI-text-detector/outputs/runs/raid-clean-frozen-20261213/`.
Không cần hiển thị hash/record IDs trong giao diện hoặc bản tóm tắt cho người dùng.
