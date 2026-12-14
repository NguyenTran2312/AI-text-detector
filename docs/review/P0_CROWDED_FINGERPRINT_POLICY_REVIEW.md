# Review policy crowded fingerprints — chưa tạo lại split

Ngày: **2026-12-14**. **Kết luận: policy P0 tôi đặt quá bảo thủ và cần sửa trước khi dùng split làm benchmark chính.** Nó biến một giới hạn của candidate retrieval thành lý do quarantine cả nhóm dữ liệu, ngay cả khi chưa có cặp văn bản nào đạt tiêu chí near-duplicate.

Đã audit code, phân tích ledger, tái dựng sketch trên Amazon, rà soát 28 QA excerpts và kiểm chứng các witness. **Chưa sửa production/preparation policy, khôi phục mẫu, tạo lại split, training, chấm detector hoặc chọn threshold.** Checkpoint và cutoff **0.969521701335907** giữ nguyên.

## 1. Evidence và phạm vi xác minh

P0 gốc: `../AI-text-detector/outputs/runs/p0-splits-20261214/`. Diagnostic mới: `../AI-text-detector/outputs/runs/p0-crowded-audit-20261214/`, tính từ repository source.

- Code: `prepare_packed.py:309–359`. Chọn 12 bottom-hash word trigrams trên full/prefix views; bucket có **hơn 512 views** là crowded. Code bỏ bucket đó khi tìm cặp, nhưng đồng thời đưa mọi unit chạm bucket và toàn bộ linked component của nó vào quarantine.
- `integrity-packed/integrity.json`: 87 global crowded buckets, 68 recorded near links; không lưu keys/cause-per-record của crowded buckets.
- `integrity-packed/group_ledger.jsonl`: 34.453/36.991 Amazon records bị cờ crowded; **0 protected-overlap và 0 ambiguous-label flags** trên Amazon. Không có nghĩa tất cả đều sạch: retrieval cũ vẫn có coverage gaps.
- Diagnostic chỉ tái dựng **Amazon-local unique full/prefix views**, không reindex toàn bộ protected SemEval/RAID. Bucket counts dưới đây là **lower bounds** của counts global. Không sử dụng detector scores hoặc final-test errors.

## 2. Cụm từ phổ biến thực sự gây quarantine

| Key sau normalization | Unique views trong bucket | Reviews có key trong sketch | ASINs có key | Reviews thuộc các linked roots bị chạm |
| --- | ---: | ---: | ---: | ---: |
| `the rest of` | 840 | 705 | 425 | 21.311 |
| `i love this` | 756 | 733 | 417 | 20.024 |
| `i didn t` | 687 | 672 | 396 | 20.167 |
| `a lot of` | 683 | 684 | 413 | 20.499 |

`i didn t` là dạng token hóa của contraction thông thường. “Views”, “reviews có key trong sketch” và toàn bộ documents chứa cụm từ không phải cùng mẫu số. Full và prefix của một review dài có thể cùng vào bucket; views được deduplicate theo canonical text. Ví dụ `the rest of` có 840 views nhưng chỉ 705 owners khác nhau. Tuy nhiên cả bốn keys vẫn xuất hiện trong hơn 512 documents: **chỉ đổi cách đếm sang document cũng chưa sửa được lỗi thiết kế**.

Hợp của bốn keys:

- **2.737 reviews** trực tiếp mang ít nhất một key này trong sketch.
- Các linked roots bị chạm chứa **30.763 reviews**, tương đương **89,3%** tổng Amazon quarantine. Bốn keys là điều kiện đủ theo code để chặn những roots này; không phải nguyên nhân duy nhất, vì còn global keys chưa tái dựng.
- **28.026 reviews** trong các roots đó không tự mang bốn keys đã xác minh. Chưa thể gọi tất cả là “pure propagation”: chúng có thể chạm một global key khác.
- **29.536 reviews quarantine** nằm trong roots không có recorded near-link. Thiếu near-link không chứng minh không có duplicate: exact links và những cặp chưa được retrieve chưa được phủ hết.

Đây là bằng chứng over-exclusion/thiếu căn cứ cho quarantine, **không phải ước lượng số reviews được chứng nhận không leakage**.

## 3. Rà soát mẫu và counterexamples

Chọn trước 20 mẫu quarantine phân tầng độ dài và tám participants của bốn witness pairs, tổng **28 records, 28 reviewer IDs, 27 ASINs**. Tất cả không trùng record, reviewer hoặc ASIN với các splits đang chọn. Đã rà soát excerpts; không dùng những samples này để suy ra tỷ lệ lỗi toàn bộ corpus hay xác thực Human authorship.

Các mẫu có nội dung đa dạng: phản ứng ngắn về series, phê bình diễn xuất/kịch bản, nhận xét dài về nội dung hoặc packaging. Có all-caps, HTML entities và informal prose thông thường. Không thấy lý do coi việc cùng một trigram là bằng chứng sao chép.

| Cụm từ chung của witness pair | Full-view Jaccard | Containment | Matcher gốc chấp nhận? |
| --- | ---: | ---: | --- |
| `the rest of` | 0,01087 | 0,02500 | Không |
| `i love this` | 0,00685 | 0,05556 | Không |
| `i didn t` | 0,00595 | 0,01370 | Không |
| `a lot of` | 0,00719 | 0,01786 | Không |

Mỗi pair khác ASIN và reviewer. Tiêu chí matcher hiện tại là **Jaccard ≥0,8**, hoặc **containment ≥0,9 với ít nhất 48 shingles ở phía ngắn**. Đây là tiêu chí so trùng dữ liệu, **không phải AI score/cutoff**. Các pairs cố ý chọn làm counterexamples, không phải random-pair prevalence estimate. Chúng không loại trừ khả năng mỗi review còn trùng một document khác.

Bốn QA reviews dài **10, 11, 14, 15 words** chỉ có **8–13 distinct trigrams** trong cả full/prefix. Chúng không được cấp fingerprint nào theo minimum 16, nhưng vẫn bị quarantine. Đây là bằng chứng trực tiếp rằng quyết định lan từ group, không đến từ fingerprint của chính review đó.

Diagnostic verification PASS: bốn negative witness pairs; 24 positive checks cho case/HTML normalization và near-copy tổng hợp; bốn zero-own-fingerprint propagation cases. Những positive fixtures chỉ chạy trong bộ nhớ, không được thêm vào dataset.

## 4. Selection bias đã đo được

| Số raw reviews của ASIN | Quality-eligible reviews | Quarantine rate |
| --- | ---: | ---: |
| 5–9 | 4.962 | 65,0% |
| 10–19 | 6.166 | 88,0% |
| 20–49 | 9.168 | 99,3% |
| 50–99 | 6.378 | **100%** |
| 100+ | 10.317 | **100%** |

Càng nhiều reviews trong một product, càng có cơ hội một review chạm key; code sau đó gắn cờ cả ASIN/component. Lệch theo product volume rất rõ. Ngược lại, quarantine rate giữa các bins độ dài nằm khoảng **92,3–94,1%**: không đủ cơ sở quy mức loại quá cao chủ yếu cho độ dài. Bias theo văn phong có khả năng xảy ra nhưng chưa được đo thành causal effect hoặc detector performance trong lượt này.

## 5. Findings và cách sửa đề xuất

| ID | Mức | Finding / evidence | Sửa đề xuất |
| --- | --- | --- | --- |
| CF-01 | High | `prepare_packed.py:328–359`: crowded là cờ ngân sách retrieval nhưng trở thành reason loại dữ liệu, không cần verified match. | Không dùng crowded làm quarantine anchor. Tách candidate-retrieval status khỏi duplicate/integrity decision. |
| CF-02 | High | Cờ yếu lan qua toàn ASIN/component; có bốn records không có own fingerprint vẫn bị chặn. | Giữ identity groups để phân role; chỉ lan exclusion từ **verified protection/conflict/match reason** theo protocol. Không lan từ posting-list overload. |
| CF-03 | Medium | Count là unique views; nhiều nguồn/generator/views ảnh hưởng posting size. Product-volume bias được xác nhận. | Ghi riêng document DF, family DF và view posting size; DF giúp chọn anchors, cap chỉ giới hạn chi phí. Không coi “phổ biến” là “không hợp lệ”. |
| CF-04 | Medium | Artifacts có số buckets/near links nhưng thiếu crowded-key/cause và similarity/view evidence cho từng quyết định. | Lưu direct trigger, propagated cause, candidate coverage và verified pair/view/Jaccard/containment. Không cần full review text trong public logs. |
| CF-05 | Medium | Tests P0 kiểm tra primitives/invariants, chưa kiểm tra semantic requirement “cụm từ chung không loại cả sản phẩm”. | Bổ sung gold fixtures dưới đây; structural PASS không chứng minh policy hợp lý hoặc benchmark đại diện. |

### Hướng ưu tiên: rare-anchor retrieval + verified-match decisions

1. **Giữ nguyên hard rules:** raw text cho model, exact/canonical/prefix matching, source/prompt/ASIN/reviewer role constraints, protected-overlap và label-conflict handling. Giữ Jaccard/containment criteria để cô lập tác động sửa retrieval. Checkpoint và model cutoff không đổi.
2. **Sửa cách tìm candidates:** trong toàn bộ shingle set, chọn deterministic anchors có document frequency thấp và posting list phù hợp budget. Khi bottom-12 gặp crowded keys, bổ sung anchors từ phần còn lại thay vì bỏ record. Count documents/families không double-count full/prefix để diễn giải rarity; view posting size vẫn dùng quản lý work. Giữ toàn bộ shingles cho phép so sánh cuối, **không xóa stopwords hoặc sửa model text**.
3. **Đóng coverage gaps có giới hạn:** dùng một retrieval pass độc lập/more anchors hoặc secondary verification trên cohort dự kiến chọn, đối chiếu protected references và các roles khác trước freeze. Records thiếu anchors được đánh dấu `coverage_pending`, không tự chứng nhận clean hoặc loại cả ASIN. Text dưới minimum shingle có `not_applicable` cho near check, vẫn giữ exact/prefix/identity checks và ghi rõ giới hạn.

DF/index này chỉ phục vụ kiểm tra trùng và grouping. Không chuyển nó thành classifier features: fitting TF-IDF hay các learned preprocessing của detector vẫn phải train-only.

Chỉ thêm verified duplicate edges vào grouping graph; `crowded` là telemetry. Một hard identity group vẫn phải ở một role. Nếu có match thật tới protected data, giữ quy tắc exclusion tương ứng; **không gỡ protection để tăng counts**.

Các lựa chọn khác:

- **Chỉ bỏ quarantine và skip crowded buckets:** phù hợp diagnostic ban đầu, chưa đủ để đóng coverage cho final benchmark.
- **Chỉ tăng 512 hoặc mở mọi crowded bucket:** không sửa nhầm lẫn giữa frequency và duplication; tăng work có thể rất lớn. Bốn local buckets đã tạo hơn một triệu view-pairs nếu mở toàn bộ, chưa tính 83 global keys còn lại.
- **Khôi phục ngay toàn bộ 34.453 reviews:** không khuyến nghị. Cần tìm lại candidates/verify matches; hiện chưa chứng nhận những records đó sạch.

Đề xuất dùng lại packed matcher đã kiểm chứng; thay anchor selection, decision reason và evidence logging trong **run preparation mới**, không chỉnh các scripts/artifacts P0 cũ. Chưa cần thay architecture hay bổ sung dịch vụ để sửa vấn đề này.

## 6. Acceptance criteria trước khi tạo lại split

- Bốn witness pairs không bị loại **chỉ vì common trigram**; bốn zero-sketch cases không tự gây group quarantine. Có reason cụ thể cho mọi exclusion hoặc coverage-pending record.
- Exact/reformatted copies, verified near-copies, protected-document overlaps và contradictory labels vẫn được xử lý đúng. Thêm fixtures có cùng trigram nhưng nội dung khác và cùng ASIN nhưng reviews khác nội dung.
- Budget caps điều khiển work, không tự đổi integrity label. Khi fallback bảo đảm cùng coverage, link decisions phải nhất quán qua caps và thứ tự input; log unresolved coverage khi không đạt.
- Trước re-split, báo actual matches, coverage gaps, restored-candidate counts và phân bố theo source×label, độ dài/product volume. **Không chọn policy để đạt một số mẫu hoặc FPR mong muốn.**
- Sau đó mới tạo version split mới, không ghi đè bản hiện tại; kiểm tra group/reviewer/ASIN/exact/prefix intersections và dữ liệu gốc. Không chạy detector hoặc dùng final metrics để chọn retrieval policy.

Chưa khẳng định số mẫu khôi phục hoặc quotas cuối. Film/topic mapping thiếu và Human-proxy labels vẫn là các giới hạn riêng, không được giải quyết bởi sửa crowded policy.

## 7. Artifacts, exposure và trạng thái

Diagnostic directory có `protocol.json`, `analysis.json`, `verification.json`, `manual_review.json`, `manual_cases.jsonl` và source scripts. **Global 87 keys không được tái dựng đầy đủ**; bốn keys này được xác nhận bằng Amazon-local lower bounds, vì vậy các nhận định về direct/indirect triggers đều giới hạn theo scope đó.

28 QA samples đã đọc được ghi vào `manual_review.json`/`exposure_reserve.json`. Khi tạo version mới, không âm thầm đưa các records và reviewer/ASIN/linked groups đã dùng để thiết kế policy vào blind holdout. Không có overlap của những QA identities này với các selected splits hiện tại.

Đã kiểm tra lại fingerprints của toàn bộ P0 selected-role files, manifests, pointer và local corpus cùng bundle inference. **Không thay đổi split hiện tại, checkpoint, model cutoff, source code P0 hay UI.** Chỉ có artifacts diagnostic và báo cáo này được tạo. Bước tiếp theo đề xuất là sửa retrieval/decision theo hướng trên và chạy gold/coverage checks trước khi được phép tạo lại split.
