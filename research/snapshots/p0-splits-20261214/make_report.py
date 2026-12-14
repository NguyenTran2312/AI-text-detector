"""Publish counts only after independent structural verification succeeds."""
from collections import Counter
from pathlib import Path
import json
import prepare as p

BASE=Path(__file__).resolve().parent
SPLITS=BASE/'splits'
REPORT=p.SOURCE/'docs/review/P0_DATA_PREPARATION_RESULTS.md'


def main():
    m=p.read(SPLITS/'manifest.json');v=p.read(SPLITS/'verification.json')
    assert v['status']=='passed_structural_checks_with_provisional_film_identity'
    assert v['manifest_sha256']==p.digest(SPLITS/'manifest.json')
    inventory=p.read(BASE/'integrity-packed/inventory.json')
    integrity=p.read(BASE/'integrity-packed/integrity.json')
    a=m['amazon'];stats=m['statistics'];q=m['raid_quotas_per_label_domain']
    # Counts and metadata only, never inspect model predictions or final review prose.
    roots=Counter();units={}
    for line in (SPLITS/'group_ledger.jsonl').open(encoding='utf-8'):
        r=json.loads(line)
        if r['kind']=='amazon':units[r['unit']]=r['group_id']
    roots.update(units.values())
    lines=[
        '# P0 — Kết quả chuẩn bị dữ liệu và split',
        '',
        'Ngày: **2026-12-14**. **Đã tải, lọc và tạo split; structural checks PASS.** Amazon panel vẫn **provisional về canonical film identity** vì metadata tải về không có tên phim. Không training, inference, fit threshold hay sửa checkpoint/UI.',
        '',
        '**Data-readiness chưa đủ để chốt benchmark đại diện/training chính:** integrity policy quarantine 34.453/36.991 Amazon candidates (93,1%), chủ yếu do crowded fingerprints. Không được diễn giải lượng quarantine này là lượng leakage đã xác nhận. Cần review safeguard này và film mapping trước bước đầu tư training; các split dưới đây là conservative pilot/reserve.',
        '',
        '## 1. Counts thực tế',
        '',
        '| Amazon Instant Video 2014, 5-core | Số reviews |',
        '| --- | ---: |',
        f"| Raw | {a['raw']:,} |",
        f"| Qua quality/English heuristic | {a['quality_eligible']:,} |",
        f"| Eligible theo integrity policy bảo thủ, phần khác quarantine | {a['integrity_eligible']:,} |",
        f"| Đủ điều kiện sau tách reviewer–ASIN | {sum(a['assignment_eligible'].values()):,} |",
        f"| Chọn calibration reserve | {a['selected']['calibration']:,} |",
        f"| Chọn final reviews FPR audit | {a['selected']['final_reviews']:,} |",
        '',
        f"Raw có **{inventory['reviewers_raw']:,} reviewer, {inventory['products_raw']:,} ASIN**; timestamp từ {inventory['time_range_utc'][0][:10]} đến {inventory['time_range_utc'][1][:10]}. Metadata có {inventory['metadata_rows']:,} rows, **0 title**. Download: reviews **9.517.526 bytes**, metadata **182.451 bytes**; gzip được đọc hết và đối chiếu counts.",
        '',
        f"Quality exclusions: **110** reviews dưới 5 words; **25** không đủ hai English function words khác nhau theo heuristic đã khóa. Latin-character screening cũng áp dụng nhưng không có exclusion riêng. Đây không phải language certification hay xác thực từng tác giả; nhãn là `human_proxy_pre_llm`, không suy từ sentiment hoặc helpfulness.",
        '',
        f"Sau integrity, {a['assignment_crossing_rows']:,} rows bị loại khỏi allocation vì reviewer và ASIN-component thuộc hai roles khác nhau. Những rows eligible nhưng không được chọn giữ ở reserve, không tự thêm vào train. Mỗi reviewer đóng góp tối đa một selected review, mỗi linked ASIN component tối đa {a['selection_cap_per_component']}. Cap được chọn theo capacity/record target trước khi scoring; không giả định 1.000 records là 1.000 phim độc lập.",
        f"Ở phần Amazon được indexing có {len(units):,} ASIN thuộc {len(roots):,} linked components; component lớn nhất chứa {max(roots.values(),default=0):,} ASIN. Đây là nhóm liên kết bởi product/text identity, không phải xác nhận các ASIN đó là cùng phim.",
        '',
        '| Amazon panel | Human | Reviewer IDs | ASINs | Linked groups |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for role,d in v['amazon'].items():
        lines.append(f"| {role} | {d['rows']:,} | {d['reviewers']:,} | {d['ASINs']:,} | {d['linked_groups']:,} |")
    lines+=['','## 2. Split cuối cùng','','Đây là **new supplement**, chưa merge vào prepared data hoặc training runs cũ. SemEval giữ nguyên toàn bộ roles.','',
        '| Role | Human | AI | Total | Amazon Human |', '| --- | ---: | ---: | ---: | ---: |']
    for role,d in stats.items():
        lines.append(f"| {role} | {d['Human']:,} | {d['AI']:,} | {d['rows']:,} | {d['amazon']:,} |")
    lines+=['',
        f"RAID development chỉ lấy các rows thuộc probe đã exposed, chia khoảng 70/30 theo linked group và seed. Các variants raw khác **không được thêm vào train**. Calibration/final RAID lấy source pairs chưa exposed, mỗi source tối đa một AI variant; quota thực mỗi label/domain là **{q['calibration']} calibration, {q['final_test']} final**.",
        '',
        '| Domain | Unexposed pair-group capacity sau integrity | Train H / AI | Validation H / AI | Calibration H / AI | Final H / AI |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    def cell(role,d,l):return next(c['n'] for c in stats[role]['cells'] if c['domain']==d and c['label']==l)
    for d in p.DOMAINS:
        cells=[]
        for role in ('train','validation','calibration','final_test'):
            cells.append(f'{cell(role,d,0):,} / {cell(role,d,1):,}')
        lines.append('| '+d+' | '+str(m['raid_pair_capacity_after_integrity'].get(d,0))+' | '+' | '.join(cells)+' |')
    lines+=['',
        '**Hai final panels khác nhau:** `final_test.jsonl` có Human+AI của bảy RAID domains; `final_reviews.jsonl` chỉ có Human Amazon. Panel Amazon chỉ hỗ trợ FPR, không thể tính recall/AUC/precision. Không ghép Human Amazon với AI IMDb để gọi là source-matched reviews benchmark. Calibration reserve chưa được dùng để chọn threshold.',
        '',
        f"Development family support: train {stats['train']['raid_family_label_support']}; validation {stats['validation']['raid_family_label_support']}. Các single-label families được giữ theo exposed-pool plan, không thêm raw variants chưa screen. Cần kiểm soát source/topic–label shortcuts trong thiết kế training sau P0; đây không phải bằng chứng leak giữa splits.",
        '',
        '## 3. Leakage và provenance đã kiểm chứng',
        '',
        f"Đã xét **{integrity['documents_checked']:,} documents**, bao gồm protected SemEval roles, RAID Human/source candidates, selected AI variants và Amazon quality candidates. Comparison dùng original normalized text, HTML/entity-normalized word view và prefix tương ứng **254 content tokens + special tokens** của tokenizer đang khóa; model-facing text vẫn nguyên bản.",
        '',
        f"Near/containment screening: {integrity['candidate_comparisons']:,} candidate comparisons, {integrity['near_links']:,} linked pairs; {integrity['crowded_buckets']:,} crowded fingerprint buckets. Candidate units thuộc crowded components bị quarantine. Candidate retrieval là heuristic, không phải exhaustive semantic search.",
        '',
        'Verifier độc lập đã xác nhận:',
        '',
        '- **0 cross-role overlap** theo record IDs, linked group/family, reviewerID và ASIN; cũng 0 theo normalized exact/canonical/model-prefix hashes.',
        '- Reserved groups không thuộc exposure/protected/ambiguous/crowded components; Human–AI pairs không tách qua roles.',
        '- Mọi selected text/label/family được đối chiếu lại với raw corpus, không sửa model input để làm kết quả đẹp hơn.',
        '- Hash của các input SemEval/RAID cũ, saved scores, toàn bộ package, threshold và UI không đổi.',
        '- **9 unit checks PASS**, gồm equivalence của packed matcher với set intersection; independent post-preparation checks PASS. Không chạy detector hoặc training.',
        '',
        'Các exclusion counts theo first-priority stage được lưu trong manifest; nguyên nhân chi tiết trong integrity/exclusion ledgers. Không diễn giải số rows bị quarantine như số vụ leakage chắc chắn: crowded fingerprints và proxy-language filtering là conservative/heuristic exclusions.',
        '',
        '### Giới hạn còn lại',
        '',
        '- Metadata thiếu title/canonical film IDs: **chỉ chứng minh reviewerID/ASIN/linked-text-component disjoint**, chưa chứng minh film/topic disjoint giữa Amazon panels hoặc Amazon–IMDb. Không gọi P0 hoàn tất mọi yêu cầu topic independence.',
        '- ReviewerID không phải identity verification; nhiều accounts/cross-post không được nhận ra vẫn có thể tồn tại. Human proxy và English heuristic có sai số.',
        '- Không có identity mapping giữa reviewer Amazon và tác giả IMDb/SemEval: zero reviewerID overlap chỉ được chứng minh giữa Amazon calibration/final, không phải author-disjoint across platforms.',
        '- Chưa loại trừ mọi paraphrase/semantic duplicates hoặc pretraining contamination. Không thêm raw AI variants ngoài manifest mà không integrity-check lại.',
        '- Calibration/final support/domain còn hữu hạn; counts lớn không phải chứng minh FPR≤5%. Không có performance metric mới trong lượt này.',
        '- Quarantine cả component có crowded fingerprints loại rất nhiều dữ liệu, có thể gây selection bias. Đây là coverage/uncertainty safeguard, không phải phát hiện hàng chục nghìn bản sao. Split này là conservative pilot; cần review policy crowding trước khi dùng làm benchmark đại diện hoặc đầu tư training chính.',
        '',
        '## 4. Điều kiện sử dụng',
        '',
        '[Official UCSD catalog](https://mcauleylab.ucsd.edu/public_datasets/data/amazon/links.html) cung cấp subset cho class projects/experimentation và yêu cầu citation. **Không tìm thấy explicit text license** cho bản 2014 trên trang đã truy cập; không gán MIT của code hoặc terms bản 2018 sang corpus này. Đây là giới hạn xác minh, không tuyên bố có blanket commercial/redistribution permission.',
        '',
        'Đã lưu source catalog snapshot và HTTP/download provenance. Corpus/splits chỉ ở local `outputs`, được Git ignore, không push/đưa review text vào web. Citation theo catalog: He & McAuley, WWW 2016; McAuley, Targett, Shi & van den Hengel, SIGIR 2015.',
        '',
        '## 5. Artifacts và bước tiếp theo',
        '',
        'Run: `../AI-text-detector/outputs/runs/p0-splits-20261214/` tính từ repository source. **Authoritative split: `splits/manifest.json`**, kèm `splits/protocol.json`, `splits/verification.json`, năm role JSONL và `splits/group_ledger.jsonl`. `current.json` trỏ vào phiên bản đã kiểm chứng. Không dùng các file partial/feasibility pass làm training inputs.',
        '',
        'Source scripts: `download.py`, `prepare_packed.py`, `finalize.py`, `verify.py`, `test_preparation.py`; raw downloads/provenance và integrity outputs giữ riêng. Các lượt đầu bị dừng vì chi phí so sánh old–old và băm shingles lặp; bản cuối giữ packed shingle sets, dùng exact necessary bounds, vẫn xét candidate–old/candidate–candidate theo cùng acceptance criteria. Reviewer assignment đổi từ majority sang independent seeded assignment dựa trên **IDs-only capacity**, không dựa model scores; các lần thử được giữ để truy xuất.',
        '',
        '**Trước training:** cần quyết định chấp nhận reviews panel provisional ở mức ASIN/reviewer, hay bổ sung canonical film mapping. Muốn review recall độc lập cần AI reviews tương ứng và protocol generation riêng. Training/calibration mới chỉ bắt đầu khi được chỉ dẫn; checkpoint/ngưỡng hiện tại vẫn khóa. Không gắn các splits này vào inference package cũ.',
    ]
    if a.get('shortfalls'):
        lines+=['','Quota shortfalls (không bù bằng replacement/tách group):', '', '```json', json.dumps(a['shortfalls'],ensure_ascii=False,indent=2),'```']
    lines+=['','Exclusion counts chung cho RAID + Amazon (final protocol, không riêng Amazon):','','| Reason | Rows |','| --- | ---: |']
    for reason,count in m['exclusions'].items():lines.append(f'| `{reason}` | {count:,} |')
    assert not REPORT.exists(),REPORT
    with REPORT.open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    p.dump(BASE/'current.json',{'split_manifest':'splits/manifest.json','verification':'splits/verification.json',
        'status':v['status'],'report':str(REPORT),'no_training':True,'no_threshold_fitting':True})
    print(str(REPORT))
    print(json.dumps({'amazon':a,'totals':{role:{k:d[k] for k in ('rows','Human','AI','amazon')} for role,d in stats.items()}},ensure_ascii=False))


if __name__=='__main__':main()
