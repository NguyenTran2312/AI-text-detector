"""Score-blind P0 preparation; all writes confined to this new run directory.

Original SemEval/RAID/package files are inputs only. No detector construction,
training, scoring, threshold fitting, network access, or dependency installation.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import blake2b, sha256
import ast
import csv
import gzip
import heapq
import html
import json
from pathlib import Path
import re
import sys
import unicodedata
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE / 'integrity-packed'
RUNS = BASE.parent
SOURCE = BASE.parents[3] / 'AI-text-detector-domain-label'
RAID = RUNS / 'raid-clean-frozen-20261213'
OLD = RUNS / 'semeval2024-local-20261212/prepared'
PACKAGE = RUNS / 'local-gpu-inference-stage1-20261213/package'
sys.path.insert(0, str(SOURCE))
from src.inference import _local_tokenizer
from src.serving_bundle import load_gpu_package
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

DOMAINS = ('abstracts', 'books', 'news', 'poetry', 'recipes', 'reddit', 'reviews', 'wiki')
GENERATORS = ('chatgpt', 'cohere', 'cohere-chat', 'gpt2', 'gpt3', 'gpt4', 'llama-chat', 'mistral', 'mistral-chat', 'mpt', 'mpt-chat')
SEED = 'p0-v1|42'
NEAR_K = 12
MAX_BUCKET = 512
MIN_SHINGLES = 16
PROTOCOL = {
    'optimization': 'skip protected-protected pairs; cache sorted uint64 shingle arrays and use exact intersection upper bounds; acceptance criteria unchanged',
    'version': 1, 'date_local': '2026-12-14', 'seed': SEED,
    'scope': 'preparation only; no training, scoring, calibration or model selection',
    'frozen_threshold': 0.969521701335907,
    'raid_development': 'original exposed probe rows only; approximately 70/30 grouped per domain; no other raw variants added to train',
    'raid_reserved': 'per non-reviews domain: 100 H+100 AI calibration, 150 H+150 AI final; same source H/AI pairs; at most one AI per source',
    'shortage': 'reduce common final quota to capacity minus 100; if capacity below 100 reduce calibration too; never break groups',
    'amazon_reserved': {'calibration_human': 100, 'final_human': 1000, 'new_training_rows': 0},
    'amazon_roles': 'ASIN-group deterministic 15/85 calibration/final; reviewer gets one role, prefer final on mixed ties; cross-role rows quarantined',
    'amazon_scope': 'Human proxy, minimum five Unicode words, Latin alphabet >=90%, >=2 distinct English function words; heuristic not language certification',
    'film_identity': 'Downloaded category metadata has no titles; ASIN/reviewer disjoint only. Film/topic independence unverified, provisional reviews panel.',
    'normalization': 'original model text retained; comparison views NFKC/casefold/whitespace, HTML-unescaped tag-stripped Unicode words, and model-visible 254-content-token prefix',
    'near': {'shingles': 'Unicode word trigrams, blake2b64', 'fingerprints': NEAR_K, 'max_bucket': MAX_BUCKET,
             'min_distinct_shingles': MIN_SHINGLES, 'jaccard': .8,
             'containment': .9, 'containment_min_shingles': 48,
             'crowded_policy': 'quarantine all candidate units incident on crowded buckets; never silently skip eligible holdout candidates',
             'coverage': 'candidate retrieval heuristic; no semantic-duplicate or pretraining-contamination guarantee'},
    'exclude': 'all new units connected to protected SemEval roles; ambiguous exact/prefix labels; crowded buckets; exposed families/topics from new holdout',
    'selection': 'metadata and stable SHA priority only, never predictions',
    'generators': GENERATORS,
}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def priority(value):
    return sha256((SEED + '|' + value).encode()).hexdigest()


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def canonical(text):
    text = html.unescape(unicodedata.normalize('NFKC', text)).casefold()
    return ' '.join(re.findall(r'\w+', re.sub(r'<[^>]{0,200}>', ' ', text), re.UNICODE))


def text_hash(value):
    return sha256(value.encode()).hexdigest()


def shingles(text):
    words = text.split()
    return frozenset(blake2b(('\0'.join(words[i:i+3])).encode(), digest_size=8).digest() for i in range(len(words)-2))


def similar(a, b):
    intersection = len(a & b)
    if not intersection:
        return False
    return (intersection / len(a | b) >= .8
            or (min(len(a), len(b)) >= 48 and intersection / min(len(a), len(b)) >= .9))


def similar_packed(a, b):
    # Same set criterion as similar(); only exact necessary bounds short-circuit.
    if len(a) > len(b):
        a, b = b, a
    la, lb = len(a), len(b)
    if not la:
        return False
    found = 0
    for start in range(0, la, 32):
        chunk = a[start:start+32]
        pos = np.searchsorted(b, chunk)
        valid = pos < lb
        found += int(np.count_nonzero(b[pos[valid]] == chunk[valid]))
        seen = min(start+32, la)
        maximum_intersection = found + la - seen
        can_jaccard = maximum_intersection / (la+lb-maximum_intersection) >= .8
        can_contain = la >= 48 and maximum_intersection / la >= .9
        if not can_jaccard and not can_contain:
            return False
    return found / (la+lb-found) >= .8 or (la >= 48 and found / la >= .9)


def language_reason(text):
    words = re.findall(r'\w+', text.casefold())
    if len(words) < 5:
        return 'under_5_words'
    letters = [c for c in text if c.isalpha()]
    if not letters or sum('LATIN' in unicodedata.name(c, '') for c in letters) / len(letters) < .9:
        return 'non_latin_or_insufficient_english_evidence'
    if len(set(words) & ENGLISH_STOP_WORDS) < 2:
        return 'insufficient_english_function_words'
    return None


class Groups:
    def __init__(self):
        self.parents = {}

    def find(self, x):
        p = self.parents.setdefault(x, x)
        while p != self.parents[p]:
            p = self.parents[p]
        while x != p:
            nxt = self.parents[x]
            self.parents[x] = p
            x = nxt
        return p

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            lo, hi = sorted((a, b))
            self.parents[hi] = lo


def parse_gzip(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                row = ast.literal_eval(line)  # metadata is Python literals; never eval
            if not isinstance(row, dict):
                raise ValueError(f'not an object at {line_number}')
            yield line_number, row


def reviewer_role(rows, product_roles):
    votes = Counter(product_roles[r['unit']] for r in rows)
    return max(('calibration', 'final_reviews'), key=lambda role: (votes[role], role == 'final_reviews'))


def main():
    ROOT.mkdir(exist_ok=False)
    assert not (ROOT / 'protocol.json').exists(), 'Run already initialized; do not overwrite'
    dump(ROOT / 'protocol.json', PROTOCOL)  # lock rules before filtering or scores
    protected_paths = [OLD / 'manifest.json', *(OLD / f'{r}.jsonl' for r in ('train','validation','calibration','final_test','adaptation')),
                       *(RAID / f for f in ('sample.jsonl','protocol.json','results.json','scores.jsonl','train_none.csv'))]
    protected = {str(p): digest(p) for p in protected_paths}
    package = load_gpu_package(PACKAGE)
    assert package.threshold.value == PROTOCOL['frozen_threshold']
    original_model = package.manifest['model_hash']
    original_package = package.manifest['artifact_id']
    docs = []
    groups = Groups()

    def add(row):
        groups.find(row['unit'])
        row['exact'] = text_hash(norm(row['text']))
        row['canon'] = canonical(row['text'])
        docs.append(row)

    for role in ('train','validation','calibration','final_test','adaptation'):
        for r in map(json.loads, (OLD / f'{role}.jsonl').open(encoding='utf-8')):
            # labels and scores of protected records are deliberately not used
            add({'id': 'protected/' + role + '/' + r['id'], 'text': r['text'], 'label': None,
                 'domain': r.get('source'), 'kind': 'protected', 'old_role': role,
                 'unit': 'protected/' + r['group_id']})
    print('protected documents indexed', len(docs), flush=True)
    sample = [json.loads(line) for line in (RAID / 'sample.jsonl').open(encoding='utf-8')]
    exposed = {r['source_id'] for r in sample}
    family_meta, human, best_ai, fallback_ai = {}, {}, {}, {}
    title_first, prompt_first = {}, {}
    csv.field_size_limit(64 * 1024 * 1024)
    raw_raid_rows = 0
    for r in csv.DictReader((RAID / 'train_none.csv').open(encoding='utf-8', newline='')):
        assert r['domain'] in DOMAINS and r['attack'] == 'none'
        raw_raid_rows += 1
        s = r['source_id']; unit = 'raid/' + s
        family_meta[s] = {'domain': r['domain'], 'title': norm(r['title'])}
        for table, key in ((title_first, (r['domain'], norm(r['title']))), (prompt_first, norm(r['prompt']))):
            if key and key != (r['domain'], ''):
                if key in table:
                    groups.union(unit, table[key])
                else:
                    table[key] = unit
        if r['model'] == 'human':
            assert s not in human
            human[s] = r
        elif s not in exposed:
            desired = GENERATORS[int(priority(s + '/generator'), 16) % len(GENERATORS)]
            rank = priority(r['id'])
            if s not in fallback_ai or rank < priority(fallback_ai[s]['id']):
                fallback_ai[s] = r
            if r['model'] == desired and (s not in best_ai or rank < priority(best_ai[s]['id'])):
                best_ai[s] = r
    assert raw_raid_rows == 467985
    print('RAID metadata inventory complete', len(family_meta), 'families', flush=True)
    for s, r in human.items():
        add({'id': r['id'], 'text': r['generation'], 'label': 0, 'domain': r['domain'], 'kind': 'raid_human',
             'unit': 'raid/' + s, 'family': s, 'generator': 'human', 'title': r['title']})
    for r in sample:
        if r['label'] == 1:
            add({'id': r['id'], 'text': r['text'], 'label': 1, 'domain': r['domain'], 'kind': 'raid_probe_ai',
                 'unit': 'raid/' + r['source_id'], 'family': r['source_id'], 'generator': r['model'],
                 'title': family_meta[r['source_id']]['title']})
    for s in sorted(set(fallback_ai)):
        r = best_ai.get(s, fallback_ai[s])
        add({'id': r['id'], 'text': r['generation'], 'label': 1, 'domain': r['domain'], 'kind': 'raid_new_ai',
             'unit': 'raid/' + s, 'family': s, 'generator': r['model'], 'title': r['title']})
    del human, best_ai, fallback_ai

    metadata = {r['asin']: r for _, r in parse_gzip(BASE / 'meta_Amazon_Instant_Video.json.gz')}
    assert len(metadata) == 30648 and not any(r.get('title') for r in metadata.values())
    rejected = []
    amazon_raw, amazon_accepted = [], []
    for line, r in parse_gzip(BASE / 'reviews_Amazon_Instant_Video_5.json.gz'):
        identity = json.dumps([r.get('reviewerID'), r.get('asin'), r.get('unixReviewTime'), r.get('reviewText')], ensure_ascii=False)
        row = {'id': 'amazon/' + text_hash(identity), 'text': r.get('reviewText'), 'label': 0,
               'domain': 'reviews', 'kind': 'amazon', 'unit': 'amazon/' + str(r.get('asin')),
               'reviewer': r.get('reviewerID'), 'asin': r.get('asin'), 'timestamp': r.get('unixReviewTime'),
               'rating': r.get('overall'), 'raw_line': line, 'generator': 'human',
               'label_basis': 'human_proxy_pre_llm'}
        amazon_raw.append(row)
        if not row['reviewer'] or row['asin'] not in metadata or not isinstance(row['text'], str) or not row['text'].strip():
            reason = 'invalid_schema_or_missing_product_metadata'
        elif not isinstance(row['timestamp'], int) or not 631152000 <= row['timestamp'] < 1406851200:
            reason = 'invalid_or_post_2014_07_timestamp'
        else:
            reason = language_reason(row['text'])
        if reason:
            rejected.append({'id': row['id'], 'stage': 'amazon_quality', 'reason': reason})
        else:
            amazon_accepted.append(row)
            add(row)
    assert len(amazon_raw) == 37126
    assert len({r['id'] for r in amazon_raw}) == len(amazon_raw)
    print('Amazon quality screen', len(amazon_accepted), '/', len(amazon_raw), flush=True)
    dump(ROOT / 'inventory.json', {'amazon_raw': len(amazon_raw), 'reviewers_raw': len({r['reviewer'] for r in amazon_raw}),
         'products_raw': len({r['asin'] for r in amazon_raw}), 'metadata_rows': len(metadata), 'metadata_titles': 0,
         'quality_eligible': len(amazon_accepted), 'quality_exclusions': dict(Counter(r['reason'] for r in rejected)),
         'time_range_utc': [datetime.fromtimestamp(min(r['timestamp'] for r in amazon_raw),timezone.utc).isoformat(),
                            datetime.fromtimestamp(max(r['timestamp'] for r in amazon_raw),timezone.utc).isoformat()],
         'raid_raw_rows': raw_raid_rows, 'raid_families': len(family_meta), 'exposed_families': len(exposed)})

    # Build actual model-visible prefixes using the local frozen tokenizer, no model.
    tokenizer = _local_tokenizer(PACKAGE / 'model/tokenizer')
    for start in range(0, len(docs), 256):
        batch = docs[start:start+256]
        enc = tokenizer([r['text'] for r in batch], add_special_tokens=False, truncation=True,
                        max_length=254, return_offsets_mapping=True)
        for r, offsets in zip(batch, enc['offset_mapping']):
            end = offsets[-1][1] if offsets else 0
            r['prefix'] = canonical(r['text'][:end])
        if start % 20000 < 256:
            print('prefix integrity', start, '/', len(docs), flush=True)
    exact_views, ambiguous_units = {}, set()
    for i, r in enumerate(docs):
        for key in (('raw', r['exact']), ('visible', text_hash(r['canon'])), ('visible', text_hash(r['prefix']))):
            if key in exact_views:
                previous = docs[exact_views[key]]
                groups.union(r['unit'], previous['unit'])
                if r['label'] is not None and previous['label'] is not None and r['label'] != previous['label']:
                    ambiguous_units.update((r['unit'], previous['unit']))
            else:
                exact_views[key] = i
    print('exact/visible-prefix groups complete', flush=True)
    views, view_owner, fingerprints, buckets = [], [], [], defaultdict(list)
    packed = []
    unique_views = {}
    for i, r in enumerate(docs):
        for value in (r['canon'], r['prefix']):
            h = text_hash(value)
            if h in unique_views:
                continue
            unique_views[h] = len(views)
            sh = shingles(value)
            if len(sh) < MIN_SHINGLES:
                continue
            j = len(views)
            views.append(value); view_owner.append(i)
            packed.append(np.array(sorted(int.from_bytes(h, "big") for h in sh), dtype=np.uint64))
            keys = heapq.nsmallest(NEAR_K, sh)
            fingerprints.append(keys)
            for k in keys:
                buckets[k].append(j)
    crowded_keys = {k for k, indices in buckets.items() if len(indices) > MAX_BUCKET}
    crowded_units = {docs[view_owner[i]]['unit'] for k in crowded_keys for i in buckets[k]}

    links, comparisons = [], 0
    for i, keys in enumerate(fingerprints):
        if docs[view_owner[i]]['kind'] == 'protected':
            continue  # old-old comparisons cannot change eligibility of any new record
        neighbors = {j for k in keys if k not in crowded_keys for j in buckets[k] if j < i}
        for j in neighbors:
            a, b = docs[view_owner[i]], docs[view_owner[j]]
            if groups.find(a['unit']) == groups.find(b['unit']):
                continue
            comparisons += 1
            if similar_packed(packed[i], packed[j]):
                groups.union(a['unit'], b['unit'])
                links.append({'left': a['id'], 'right': b['id'], 'kind': 'near_or_contained_visible_view'})
        if i % 20000 == 0:
            print('near integrity', i, '/', len(views), 'links', len(links), flush=True)

    protected_roots = {groups.find(r['unit']) for r in docs if r['kind'] == 'protected'}
    crowded_roots = {groups.find(u) for u in crowded_units}
    ambiguous_roots = {groups.find(u) for u in ambiguous_units}
    exposed_roots = {groups.find('raid/' + s) for s in exposed}
    disallowed = protected_roots | crowded_roots | ambiguous_roots
    eligible = []
    for r in docs:
        r['root'] = groups.find(r['unit'])
        if r['kind'] == 'protected':
            continue
        reason = ('protected_semEval_overlap_component' if r['root'] in protected_roots else
                  'crowded_fingerprint_component' if r['root'] in crowded_roots else
                  'contradictory_exact_or_visible_labels' if r['root'] in ambiguous_roots else None)
        if r['kind'] == 'amazon' and r['root'] in exposed_roots:
            reason = reason or 'exposed_RAID_component'
        if reason:
            rejected.append({'id': r['id'], 'stage': 'integrity', 'reason': reason})
        else:
            eligible.append(r)
    dump(ROOT / 'integrity.json', {'documents_checked': len(docs), 'unique_near_views': len(views),
        'candidate_comparisons': comparisons, 'near_links': len(links), 'crowded_buckets': len(crowded_keys),
        'crowded_candidate_units': len([u for u in crowded_units if not u.startswith('protected/')]),
        'links': links, 'method': PROTOCOL['near'], 'film_titles_unavailable': True,
        'protected_input_checks_use': 'texts/group metadata only; no labels/scores for assignment',
        'all_unselected_raw_ai_variants': 'source/prompt/title linkage only; not near-screened unless included; no unselected variants permitted in training manifest'})
    print('integrity filtering complete', len(eligible), 'candidate documents', flush=True)
    output = defaultdict(list)
    assigned = {}

    # Partition only exposed probe records for development, not newly visible raw variants.
    probe_ids = {r['id'] for r in sample}
    dev_by_domain = defaultdict(lambda: defaultdict(list))
    for r in eligible:
        if r['id'] in probe_ids and r['kind'].startswith('raid_'):
            dev_by_domain[r['domain']][r['root']].append(r)
    for d in DOMAINS:
        items = sorted(dev_by_domain[d].items(), key=lambda x: priority(x[0]))
        for n, (root, rows) in enumerate(items):
            role = 'train' if int(priority(root + '/development-role'), 16) % 100 < 70 else 'validation'
            previous = assigned.setdefault(root, role)
            assert previous == role, 'Cross-domain component needs a single allocation'
            output[role].extend(rows)

    # Choose unseen source pairs, one family per linked component, then common quota.
    pairs = defaultdict(dict)
    for r in eligible:
        if r['kind'] in ('raid_human', 'raid_new_ai') and r['root'] not in exposed_roots and r['root'] not in assigned:
            pairs[r['family']][r['label']] = r
    candidates = defaultdict(dict)
    for family, pair in pairs.items():
        if pair.keys() != {0, 1} or pair[0]['domain'] == 'reviews':
            continue
        r = pair[0]; root = r['root']; d = r['domain']
        old = candidates[d].get(root)
        if old is None or priority(family) < priority(old[0]['family']):
            candidates[d][root] = pair
    seven = tuple(d for d in DOMAINS if d != 'reviews')
    capacities = {d: len(candidates[d]) for d in seven}
    cal_quota = min(100, max(1, int(.4 * min(capacities.values()))))
    final_quota = min(150, min(capacities.values()) - cal_quota)
    assert cal_quota > 0 and final_quota > 0, capacities
    for d in seven:
        ordered = sorted(candidates[d].items(), key=lambda x: priority(x[0]))
        # Round-robin among preassigned generators to avoid one generator dominating.
        by_gen = defaultdict(list)
        for root, pair in ordered:
            by_gen[pair[1]['generator']].append((root, pair))
        for role, quota in (('calibration', cal_quota), ('final_test', final_quota)):
            taken = 0
            while taken < quota:
                made_progress = False
                for gen in GENERATORS:
                    if taken == quota:
                        break
                    if by_gen[gen]:
                        root, pair = by_gen[gen].pop(0)
                        assert root not in assigned
                        assigned[root] = role
                        output[role].extend((pair[0], pair[1]))
                        taken += 1; made_progress = True
                assert made_progress

    # Amazon kept outside train. First partition products/components, then purge reviewer crossing.
    amazon = [r for r in eligible if r['kind'] == 'amazon' and r['root'] not in assigned]
    product_roles = {r['root']: ('calibration' if int(priority(r['root'] + '/role'),16) % 100 < 15 else 'final_reviews') for r in amazon}
    by_reviewer = defaultdict(list)
    for r in amazon:
        by_reviewer[r['reviewer']].append(r)
    review_roles = {reviewer: reviewer_role([dict(r, unit=r['root']) for r in rows], product_roles) for reviewer, rows in by_reviewer.items()}
    amazon_role_pool = defaultdict(list)
    for r in amazon:
        role = product_roles[r['root']]
        if review_roles[r['reviewer']] != role:
            rejected.append({'id': r['id'], 'stage': 'amazon_assignment', 'reason': 'reviewer_product_role_crossing'})
        else:
            amazon_role_pool[role].append(r)
    amazon_counts = {}
    for role, target in (('calibration',100), ('final_reviews',1000)):
        selected = []; seen_exact = set(); per_reviewer = Counter(); per_root = Counter()
        for r in sorted(amazon_role_pool[role], key=lambda x: priority(x['id'])):
            if len(selected) == target:
                break
            if r['exact'] in seen_exact or per_reviewer[r['reviewer']] >= 1 or per_root[r['root']] >= 2:
                continue
            selected.append(r); seen_exact.add(r['exact']); per_reviewer[r['reviewer']] += 1; per_root[r['root']] += 1
        amazon_counts[role] = len(selected)
        output[role].extend(selected)
        for r in selected:
            assert r['root'] not in assigned or assigned[r['root']] == role
            assigned[r['root']] = role

    # Record all identities/groups and explicit provenance; model-facing records retain original text.
    files = {}; statistics = {}
    selected_ids = set()
    for role in ('train','validation','calibration','final_test','final_reviews'):
        rows = sorted(output[role], key=lambda r: priority(r['id']))
        assert len({r['id'] for r in rows}) == len(rows)
        with (ROOT / f'{role}.jsonl').open('x', encoding='utf-8') as stream:
            for r in rows:
                assert r['id'] not in selected_ids
                selected_ids.add(r['id'])
                serialized = {'id': r['id'], 'text': r['text'], 'label': r['label'], 'group_id': r['root'],
                    'source': r['domain'], 'generator': r['generator'], 'dataset': 'amazon_2014' if r['kind']=='amazon' else 'raid_clean',
                    'family': r.get('family'), 'reviewer': r.get('reviewer'), 'asin': r.get('asin'),
                    'label_basis': r.get('label_basis', 'RAID_metadata'),
                    'exact_sha256': r['exact'], 'canonical_sha256': text_hash(r['canon']), 'prefix_sha256': text_hash(r['prefix'])}
                stream.write(json.dumps(serialized,ensure_ascii=False)+'\n')
        files[role] = digest(ROOT / f'{role}.jsonl')
        statistics[role] = {'rows': len(rows), 'Human': sum(r['label']==0 for r in rows), 'AI': sum(r['label']==1 for r in rows),
            'groups': len({r['root'] for r in rows}),
            'cells': [{'domain':d, 'label':label, 'n':sum(r['domain']==d and r['label']==label for r in rows)} for d in DOMAINS for label in (0,1)],
            'generators_AI':dict(Counter(r['generator'] for r in rows if r['label']==1)),
            'amazon':sum(r['kind']=='amazon' for r in rows)}
    with (ROOT / 'group_ledger.jsonl').open('x', encoding='utf-8') as stream:
        for r in docs:
            if r['kind'] != 'protected':
                stream.write(json.dumps({'id':r['id'],'unit':r['unit'],'group_id':r['root'],'kind':r['kind'],
                    'exposed':r['root'] in exposed_roots,'protected_overlap':r['root'] in protected_roots,
                    'crowded':r['root'] in crowded_roots,'ambiguous':r['root'] in ambiguous_roots,
                    'group_role':assigned.get(r['root'],'quarantine_or_reserve'),'selected':r['id'] in selected_ids},ensure_ascii=False)+'\n')
    with (ROOT / 'exclusions.jsonl').open('x', encoding='utf-8') as stream:
        for r in sorted(rejected,key=lambda x:(x['stage'],x['id'])):
            stream.write(json.dumps(r,ensure_ascii=False)+'\n')
    for path, expected in protected.items():
        assert digest(path) == expected, path
    package_after = load_gpu_package(PACKAGE)
    assert package_after.manifest['model_hash'] == original_model and package_after.manifest['artifact_id'] == original_package
    manifest = {'status':'prepared_provisional_film_identity', 'date_local':'2026-12-14', 'protocol_sha256':digest(ROOT/'protocol.json'),
        'script_sha256':digest(Path(__file__)), 'files':files, 'statistics':statistics,
        'raid_pair_capacity_after_integrity':capacities,'raid_quotas_per_label_domain':{'calibration':cal_quota,'final_test':final_quota},
        'amazon':{'raw':len(amazon_raw),'quality_eligible':len(amazon_accepted),'integrity_eligible':len(amazon),
                  'assignment_eligible':{k:len(v) for k,v in amazon_role_pool.items()},'selected':amazon_counts,
                  'author_claim':'reviewerID-disjoint, at most one selected review/reviewer',
                  'topic_claim':'ASIN/linked-text-component disjoint; canonical film identity unavailable',
                  'language_claim':'heuristic English screen; not certified'},
        'exclusions':dict(Counter(r['stage']+'/'+r['reason'] for r in rejected)),
        'unselected_eligible_records':sum(r['id'] not in selected_ids for r in eligible),
        'protected_inputs':protected,'model_unchanged':True,'threshold_unchanged':True,
        'no_training':True,'no_model_inference':True,'no_threshold_fitting':True,
        'scope_limitations':['Amazon canonical film/title mapping unavailable; provisional panel',
             'near candidate retrieval heuristic, no semantic coverage guarantee',
             'Human proxy labels from dated corpus; not individually authenticated',
             'unselected raw AI variants cannot be appended without new integrity checks'],
        'independent_verification_required':True}
    dump(ROOT / 'manifest.json',manifest)
    print(json.dumps({'status':manifest['status'],'statistics':statistics,'amazon':manifest['amazon'],'raid_capacity':capacities},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
