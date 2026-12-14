# P0 — Human reviews độc lập và phương án chia dữ liệu

Ngày tra cứu: **2026-12-13**. Trạng thái: **đề xuất để xem trước, chưa tạo split**.

Đã đọc báo cáo RAID, đối chiếu code grouping/protocol, tra cứu nguồn chính thức và kiểm tra metadata title/source của raw RAID hiện có. Chưa tải corpus/model, tạo training data, training, inference hoặc calibration. Checkpoint B-seed44 và cutoff **0.969521701335907** giữ nguyên. Không sửa code/UI hoặc các split SemEval cũ.

## 1. Phương án ưu tiên

**Dùng Amazon Instant Video 5-core bản 2014 làm nguồn Human reviews ngoài IMDb, trước mắt chỉ reserve cho calibration tương lai và final FPR audit.** Dùng RAID đã lộ kết quả làm development pool có grouping; giữ phần RAID chưa score làm calibration/final holdout riêng.

Lý do: nguồn khác nền tảng với reviews của RAID, vẫn gần movie/TV reviews; không cần tạo AI mới để bắt đầu kiểm tra false positives. Tuy nhiên đây chưa phải bộ Human+AI reviews độc lập hoàn chỉnh. Không đưa riêng Human Amazon vào train rồi để AI reviews chỉ đến từ IMDb: sẽ tạo tương quan source–label mới.

**“Độc lập” cần phân biệt:** khác nền tảng; không trùng document/family; không trùng author/topic giữa các split; không dùng holdout để chọn cấu hình. Một nguồn mới không tự động đạt cả bốn. Chưa chứng minh corpus không xuất hiện trong pretraining của RoBERTa.

## 2. Các nguồn đã xác minh

| Nguồn | Evidence truy cập | Vai trò đề xuất | Hạn chế / điều chưa xác minh |
| --- | --- | --- | --- |
| **Amazon Instant Video, 2014, 5-core** | Official UCSD catalog liệt kê **37.126 reviews**; schema có text, reviewer/product IDs và timestamp; dữ liệu tới 07/2014. [Catalog](https://mcauleylab.ucsd.edu/public_datasets/data/amazon/datasets.html) | **Ưu tiên**: external Human reviews FPR audit | Chưa tải/kiểm tra file, dung lượng, English coverage, counts sau grouping hoặc license cụ thể. 5-core có selection bias. Review dịch vụ streaming không hoàn toàn tương đương phê bình phim IMDb. |
| **Amazon Movies & TV, 2018** | Official UCSD page: 8.765.568 reviews full; 3.410.019 ở 5-core; thời gian tới 10/2018. [Catalog](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/index.html) | Dự phòng nếu bản nhỏ thiếu text dài/film coverage | Lớn hơn đáng kể; chưa tải hay xác nhận bytes. Trang tác giả yêu cầu research use và nói không sở hữu dữ liệu để cấp license; không suy diễn thành quyền tái phân phối. [Ghi chú tác giả](https://raw.githubusercontent.com/nijianmo/nijianmo.github.io/master/amazon_complete/dataset.html) |
| **Stanford aclIMDb v1.0, Maas et al., 2011** | [Nguồn chính thức](https://ai.stanford.edu/~amaas/data/sentiment/), [paper ACL 2011](https://aclanthology.org/P11-1015/); 50.000 sentiment-labeled reviews và phần unlabeled bổ sung | Chỉ là phương án bổ sung cùng nguồn sau overlap checks; **không chọn làm external platform holdout** | RAID reviews vốn lấy từ Maas/IMDb: [RAID, Appendix E.1](https://aclanthology.org/2024.acl-long.674.pdf). Train/test của sentiment không bảo đảm độc lập với detector. Nhãn positive/negative là sentiment, không phải Human/AI. |
| **Cornell polarity v2.0, 2004** | [Official README](https://www.cs.cornell.edu/people/pabo/movie-review-data/poldata.README.2.0.txt): 2.000 processed/down-cased reviews, raw từ IMDb archive/newsgroup | Trì hoãn | Không sạch về source independence; bản processed thay đổi format/case. Không chọn chỉ vì file nhỏ. |

Các nguồn cũ giúp giảm rủi ro văn bản được viết bằng LLM hiện đại nhưng **không chứng minh từng review là Human**: vẫn có bots, templates, copy/reposts hoặc sai provenance. Dùng nhãn `human_proxy_pre_llm`, giữ provenance và manual QA trên development sample. Không chọn/xóa mẫu vì detector hiện tại cho score cao. Không scrape review mới hoặc coi `verified purchase` là bằng chứng authorship.

Đối với bản 2014, chưa thấy giấy phép rõ ở catalog đã truy cập. Điều kiện của bản 2018 không tự động áp cho bản 2014; không lấy license MIT của code RAID hoặc license một mirror gán sang text. Cần ghi lại terms/version trước nhập corpus; báo cáo công khai chỉ dùng số tổng hợp, không mặc định có quyền phát hành lại review text. Đây là gap về evidence, không kết luận cấm sử dụng.

## 3. Kiểm tra lại quỹ dữ liệu hiện có

Theo `../AI-text-detector/outputs/runs/raid-error-analysis-20261213/analysis.json`, còn **2.271 eligible Human source families** chưa thuộc probe, trước grouping theo title/near duplicates:

| Domain | Eligible Human families trước title/near grouping |
| --- | ---: |
| abstracts | 315 |
| books | 341 |
| news | 308 |
| poetry | 318 |
| recipes | 321 |
| reddit | 337 |
| reviews | **0** |
| wiki | 331 |

Kiểm tra metadata thêm trong lượt P0, không đọc predictions của dữ liệu chưa dùng:

| Domain | Raw unscored families | Sau loại title đã xuất hiện trong probe |
| --- | ---: | ---: |
| books | 341 | 339 |
| news | 334 | 315 |
| poetry | 329 | 314 |
| reddit | 339 | 338 |

Các hàng này là **raw metadata counts**, chưa intersect với eligible canonical texts ở bảng trên; không trừ hai bảng để suy ra final capacity. Các domain còn lại không giảm ở phép kiểm tra exact normalized title này. Mọi domain đều có title không rỗng trong file đã đọc.

RAID reviews có **943 source families nhưng 941 normalized titles**. Vì vậy source_id đơn thuần chưa đủ loại shared-topic/prompt overlap. Title matching là conservative grouping, không chứng minh semantic identity; các title quá chung cần quarantine hoặc thêm metadata, không tự coi mọi bài cùng một từ là cùng tác phẩm.

## 4. Thiết kế split tối thiểu đề xuất

Tất cả số dưới là **target quotas**, không phải dataset đã tạo. Ưu tiên groups và integrity hơn đạt đúng tỷ lệ rows. Seed/sampling rule sẽ khóa trước khi thấy score mới.

| Vai trò | Nguồn / target | Được dùng làm gì |
| --- | --- | --- |
| **SemEval hiện tại** | Giữ nguyên train/validation/calibration/final-test/adaptation; không chuyển role | Train nền cũ và regression theo protocol cũ. Test đã từng đánh giá chỉ là historical regression, không phải final mới cho lượt cải thiện. |
| **RAID development-train** | Khoảng **70% groups** trong pool đã exposed; chỉ dùng sau approval cho lượt cải thiện | Huấn luyện tương lai; Human+AI cùng domain, giới hạn số variants/family và cân cell. |
| **RAID development-validation** | Khoảng **30% groups** còn lại của exposed pool | Chọn model/config, error analysis. Không gọi là blind external test. |
| **Calibration reserve — 7 RAID domains** | **100 Human + 100 AI/domain**, lấy từ unscored/unexposed groups | 700 Human + 700 AI; reserve cho calibration của candidate mới về sau. Chưa score/fit threshold hiện tại. |
| **Calibration reserve — reviews** | **100 Human Amazon**, khác reviewer/film/duplicate group với final reviews | Human support để có tám domain trong FPR calibration; chưa có AI reviews mới. |
| **Final holdout — 7 RAID domains** | **150 Human + 150 AI/domain**, tách hoàn toàn calibration/development | 1.050 Human + 1.050 AI; đo FPR/recall/AUC sau candidate freeze. |
| **Final reviews FPR audit** | **1.000 Human Amazon**, độc lập với calibration/development | Đo false positives trên nguồn ngoài IMDb; **không tính recall/AUC/precision** từ Human-only data. |
| **Quarantine / reserve** | Mọi dữ liệu chưa dùng hoặc không đạt provenance/grouping | Không tự thêm vào train khi thiếu quota. |

“7 domains” = abstracts, books, news, poetry, recipes, reddit, wiki. Với cả hai labels, chỉ chọn **tối đa một AI variant/source family** trong calibration/final để tránh nhân một nguồn thành nhiều quan sát giả độc lập; cân generator/decoding trong giới hạn capacity, chọn bằng metadata trước scores. Train có thể có nhiều variants nhưng phải kiểm soát loss mass/family.

Human và AI có thể cùng một family **trong cùng split**. Tất cả variants và các document/topic liên quan phải cùng role; không bắt buộc chọn Human và AI từ cùng family nếu quotas/coverage không cho phép, nhưng grouping vẫn áp dụng trên toàn pool.

Tổng calibration reserve: **800 Human + 700 AI**, Human đều tám domain. Final có **hai panels riêng**: 7-domain Human+AI và external reviews Human-only. Không báo đây là “full independent eight-domain detection benchmark”; không ghép Amazon Human với AI IMDb rồi gọi AUROC của source-matched reviews. Nếu cần review recall, phải bổ sung AI reviews đúng task/source/topic với protocol generation riêng đã duyệt.

Mục tiêu 1.100 Human Amazon là số **records sau lọc**, không giả định có 1.100 reviewer/product groups độc lập. Sẽ báo số reviewer, film và effective clusters. Calibration 100 Human/domain chỉ cho estimate thô; final 150 Human/domain cũng chưa đủ bảo đảm FPR≤5% từng domain. Ví dụ giả định 50 FP/1.000 Human có Wilson 95% CI khoảng 3,81–6,53%, trước cluster dependence; đây không phải kết quả detector. Final sẽ báo CI theo family/topic và thêm reviewer nếu cần.

Với 250 Human families/domain cho calibration+final, vẫn có headroom so capacity cũ khoảng 300/domain, nhưng không bảo đảm sau near grouping. Nếu không đủ: giảm quotas đồng đều theo một rule khóa trước hoặc tìm thêm nguồn; **không tách group, không lấy mẫu đã lộ, không lặp rows để đủ số**. Phần còn lại chưa phân vai sẽ reserve, chưa tự đưa vào train.

## 5. Quy tắc chống leakage

### Thứ tự xử lý

1. **Lập exposure ledger trước:** SemEval roles cũ; 16.000 RAID đã score; mọi variants của các family đó; các topics/titles/duplicate components liên quan. Giữ nguyên files cũ. Những gì đã exposed không được lọt vào calibration/final mới.
2. **Đóng provenance:** dataset/release/category/URL, archive digest và terms snapshot, ngày tải, time window, source IDs, field mapping, sampling seed/version. Chưa thực hiện download trong P0 này.
3. **Xây identity groups trên toàn candidate pool trước sampling:** RAID source_id + prompt/document identity + normalized domain/title; Amazon review identity + reviewerID + ASIN, rồi canonical film/product variants khi có metadata. Không dùng raw IDs như model features.
4. **Cross-corpus overlap checks:** normalized exact text NFKC/casefold/whitespace; HTML/entity/markup-normalized view chỉ để dò duplicates; word-shingle near matches, contained excerpts/crops và prefix mà model thực sự nhìn thấy. Metadata title/canonical film giúp nối bản DVD/streaming/IMDb của cùng tác phẩm. Model vẫn nhận original text; không clean riêng Human Amazon.
5. **Reserve final/calibration trước**, rồi mới chia development-train/validation. Chọn score-blind, stratify domain/label/length/generator theo capacity. Không chọn Amazon vì nó là FP/TN của checkpoint hiện tại; không loại mẫu khó dựa vào score.
6. **Khóa manifests và kiểm tra invariants**, sau đó mới mở development cho thiết kế training. Holdout chỉ cho phép integrity/metadata checks; không mở scores/errors cho người chọn cấu hình.

### Grouping thực tế, tránh giant component

Một reviewer có thể review nhiều phim, một phim có nhiều reviewers. Nối mọi reviewer–film thành connected component trên Amazon 5-core có thể tạo một nhóm rất lớn, khiến random group split không còn khả thi.

Đề xuất chia deterministic theo **canonical film/product group** trước; reviewer được gán đúng một role; các rows nối chéo roles phải quarantine. Không giữ cùng author ở calibration và final chỉ để đạt quota. Nếu một component chứa shared text/document, vẫn phải giữ nguyên component, không cắt liên kết duplicate. Các title aliases chưa map được không được dùng để tuyên bố film-disjoint; quarantine hoặc ghi rõ claim yếu hơn.

Amazon calibration/final cùng platform nhưng khác documents/authors/topics: đây là **sample-disjoint evaluation sau target-domain calibration**, không phải hoàn toàn unseen-source test. Nếu muốn kiểm tra platform chưa từng dùng để calibration, cần một nguồn thứ ba hoặc để toàn Amazon ở final và chấp nhận calibration thiếu reviews; đó là protocol khác, không đổi âm thầm.

### Quan hệ với SemEval/test cũ

- Không thay membership hoặc dùng metrics/errors từ final-test cũ để chọn split, weights hay generator mix mới.
- Kiểm tra overlap với các role đã khóa dùng provenance/fingerprint index và metadata, không lấy labels/scores final-test làm feature lựa chọn. Nếu phát hiện match với holdout cũ, loại/quarantine **candidate mới**, không sửa holdout cũ.
- Các pairs Human–AI cùng source có labels khác nhau là bình thường; chỉ normalized **text giống nhau mà labels trái nhau** mới cần audit/quarantine.
- Không gọi final mới là unseen-generator chỉ vì khác source family: generator có thể đã xuất hiện ở development. Leave-generator-family-out là thí nghiệm riêng nếu sau này chốt, phải loại mọi base/chat/version tương ứng khỏi train; không tự thêm vào P0 này.

## 6. Tương thích code hiện tại và checks cần có

Code hiện có: [src/data.py:20](../../src/data.py#L20) nhận group_id/document_id/prompt_id; [src/data.py:25](../../src/data.py#L25) giữ original model text và ghi normalization/grouping recipe; [src/data.py:56](../../src/data.py#L56) hỗ trợ pooled development với explicit split plan, giữ nguyên final input.

Near-duplicate checker hiện dùng word-trigram fingerprints/Jaccard 0,8 và bỏ qua oversized buckets; chính code gọi coverage là heuristic. **Không được coi PASS hiện tại là bằng chứng không có mọi near duplicates.** Cần báo skipped buckets, cross-role high-similarity candidates và excerpt/prefix collisions; không thay matcher chỉ vì detector results đẹp hơn.

Sau khi duyệt thiết kế, bước implementation P0 tối thiểu sẽ tạo inventory + exposure/group ledger + split manifest mới trong run riêng; adapter metadata nếu cần, chưa đổi training architecture. Acceptance checks:

- Không giao nhau record IDs, normalized duplicate components, family/document/prompt groups giữa roles; canonical film/reviewer intersections bằng 0 trong các nguồn đủ metadata.
- Calibration/final mới không chứa exposed families/topics; trace được mọi exclusion và tỷ lệ mất dữ liệu.
- Số lượng thực theo domain/label/length/generator/film/author được ghi, không báo quotas dự kiến như counts thật.
- Metadata, sentiment ratings, timestamp, domain và generator không đưa vào model input.
- Sample selection/assignment reproducible cùng seed; đổi thứ tự raw rows không đổi membership theo stable sampling rule.
- No calibration/final access từ train/model selection; threshold/model artifacts cũ không đổi; không auto-score reserved holdout.
- Holdout review provenance thiếu/không rõ language/film mapping phải được ghi/quarantine trước scoring; không dùng detector để quyết định Human label.

Đây là checks được đề xuất; **chưa có split để chạy chúng**. Không chạy tests training vì không sửa code.

## 7. Việc cần chốt và bước đầu tiên

**Khuyến nghị xem trước:** chọn Amazon Instant Video 2014 cho FPR audit, bản Movies & TV 2018 dự phòng; triển khai split hai-panel theo bảng, giữ Human Amazon ngoài train. Không cần gọi paid API hoặc tạo AI reviews trong giai đoạn này.

Chưa xác minh được archive bytes, archive revision/license cụ thể, counts sau cleaning/grouping, English/film-content coverage và cross-platform duplicates. Vì vậy **chưa thể tuyên bố tìm được 1.100 mẫu độc lập đã sạch** hoặc P0 data-integrity đã hoàn thành.

Bước kế tiếp sau khi duyệt phương án: xác minh link/terms/dung lượng, lấy đúng subset nhỏ + metadata cần thiết, chạy inventory/overlap không dùng model; trình manifests/counts thực trước mọi training hoặc calibration. Nếu insufficient capacity, báo lại và giữ holdout sạch thay vì nới rule ngầm. Việc đổi threshold cho candidate tương lai hoặc dùng corpus mới để train cần chỉ dẫn tiếp theo; cutoff/checkpoint hiện tại vẫn khóa.
