"""Independent post-preparation invariants; read-only except new verification.json."""
from collections import Counter
from hashlib import sha256
import csv
import gzip
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
ROOT = BASE / 'splits'
RUNS = BASE.parent
SOURCE = BASE.parents[3] / 'AI-text-detector-domain-label'
sys.path.insert(0, str(SOURCE))
from src.serving_bundle import load_gpu_package


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    h = sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def rows(path):
    return [json.loads(l) for l in path.open(encoding='utf-8')]


def main():
    assert not (ROOT / 'verification.json').exists()
    manifest = read(ROOT / 'manifest.json')
    protocol = read(ROOT / 'protocol.json')
    assert digest(ROOT/'protocol.json') == manifest['protocol_sha256']
    assert digest(ROOT/manifest['preparation_script']) == manifest['script_sha256']
    for path,expected in manifest['dependency_scripts'].items():
        assert digest(ROOT/path)==expected
    assert digest(BASE/'download.json')==manifest['download_manifest_sha256']
    assert digest(BASE/'integrity-packed/manifest.json')==manifest['parent_manifest_sha256']
    assert digest(BASE/'integrity-packed/integrity.json')==manifest['integrity_sha256']
    for name,info in read(BASE/'download.json')['files'].items():
        assert digest(BASE/name)==info['sha256']
    data = {role: rows(ROOT/f'{role}.jsonl') for role in manifest['files']}
    ledger = {r['id']:r for r in rows(ROOT/'group_ledger.jsonl')}
    parent_ledger={r['id']:r for r in rows(BASE/'integrity-packed/group_ledger.jsonl')}
    for rid,r in ledger.items():
        old=parent_ledger[rid]
        assert all(r[k]==old[k] for k in ('unit','group_id','kind','exposed','protected_overlap','crowded','ambiguous'))
    owners = {field:{} for field in ('id','group_id','family','asin','reviewer','exact_sha256','canonical_sha256','prefix_sha256')}
    checks = []
    for role, records in data.items():
        assert len({r['id'] for r in records}) == len(records)
        assert digest(ROOT/f'{role}.jsonl') == manifest['files'][role]
        counts = Counter(r['label'] for r in records)
        expected = manifest['statistics'][role]
        assert (len(records),counts[0],counts[1]) == (expected['rows'],expected['Human'],expected['AI'])
        for r in records:
            assert r['label'] in (0,1) and isinstance(r['text'],str) and r['text'].strip()
            for field,index in owners.items():
                value = r.get(field)
                if value is not None:
                    assert index.setdefault(value,role) == role, (field,role)
            l = ledger[r['id']]
            assert l['selected'] and l['group_role'] == role and l['group_id'] == r['group_id']
            assert not any(l[k] for k in ('protected_overlap','crowded','ambiguous'))
            if role in ('calibration','final_test','final_reviews'):
                assert not l['exposed']
            if r['dataset']=='amazon_2014':
                assert role in ('calibration','final_reviews') and r['label']==0
                assert r['label_basis']=='human_proxy_pre_llm'
    checks.extend(['role ID/group/family/reviewer/ASIN intersections zero',
                   'role exact/canonical/model-prefix hash intersections zero',
                   'selected groups exclude protected, exposed-reserved, ambiguous and crowded components',
                   'Amazon Human-only and outside train/validation'])
    for role,quota in manifest['raid_quotas_per_label_domain'].items():
        rr = [r for r in data[role] if r['dataset']=='raid_clean']
        domains = ('abstracts','books','news','poetry','recipes','reddit','wiki')
        for d in domains:
            subset = [r for r in rr if r['source']==d]
            assert Counter(r['label'] for r in subset) == Counter({0:quota,1:quota})
            assert len({r['family'] for r in subset}) == quota
            assert all(Counter(r['label'] for r in subset if r['family']==family)==Counter({0:1,1:1}) for family in {r['family'] for r in subset})
    checks.append('reserved RAID quotas match manifests; one Human/one AI per family, no replacement')
    selected_raid = {r['id']:r for rs in data.values() for r in rs if r['dataset']=='raid_clean'}
    csv.field_size_limit(64*1024*1024)
    checked = set()
    with (RUNS/'raid-clean-frozen-20261213/train_none.csv').open(encoding='utf-8',newline='') as f:
        for raw in csv.DictReader(f):
            if raw['id'] in selected_raid:
                r=selected_raid[raw['id']]
                assert r['text']==raw['generation'] and r['family']==raw['source_id']
                assert r['label']==int(raw['model']!='human') and r['source']==raw['domain']
                checked.add(raw['id'])
    assert checked==set(selected_raid)
    selected_amazon = {r['id']:r for rs in data.values() for r in rs if r['dataset']=='amazon_2014'}
    checked=set()
    with gzip.open(BASE/'reviews_Amazon_Instant_Video_5.json.gz','rt',encoding='utf-8') as f:
        for raw in map(json.loads,f):
            identity=json.dumps([raw.get('reviewerID'),raw.get('asin'),raw.get('unixReviewTime'),raw.get('reviewText')],ensure_ascii=False)
            rid='amazon/'+sha256(identity.encode()).hexdigest()
            if rid in selected_amazon:
                r=selected_amazon[rid]
                assert r['text']==raw['reviewText'] and r['reviewer']==raw['reviewerID'] and r['asin']==raw['asin']
                checked.add(rid)
    assert checked==set(selected_amazon)
    checks.append('every selected original text/label/family bound independently to raw corpus; no altered model text')
    for path,expected in manifest['protected_inputs'].items():
        assert digest(path)==expected,path
    package = load_gpu_package(RUNS/'local-gpu-inference-stage1-20261213/package')
    old = read(RUNS/'raid-clean-frozen-20261213/results.json')
    assert package.threshold.value==old['threshold']==protocol['frozen_threshold']
    assert package.manifest['artifact_id']==old['artifact_id']
    reference=manifest['reference_inference_package']
    assert reference['artifact_id']==package.manifest['artifact_id'] and reference['model_hash']==package.manifest['model_hash']
    assert reference['threshold_value']==package.threshold.value
    assert reference['manifest_sha256']==digest(Path(reference['path'])/'serving.json')
    previous = read(RUNS/'raid-clean-frozen-20261213/verification.json')
    for name,expected in previous['current_UI_files'].items():
        assert digest(SOURCE/name)==expected
    checks.extend(['SemEval/RAID input files and scores unchanged','frozen checkpoint/threshold/runtime and UI unchanged'])
    amazon = {role:[r for r in rs if r['dataset']=='amazon_2014'] for role,rs in data.items()}
    amazon_summary = {role:{'rows':len(rs),'reviewers':len({r['reviewer'] for r in rs}),
        'ASINs':len({r['asin'] for r in rs}),'linked_groups':len({r['group_id'] for r in rs})} for role,rs in amazon.items() if rs}
    for role,rs in amazon.items():
        if rs:
            assert max(Counter(r['reviewer'] for r in rs).values())==1
            assert max(Counter(r['group_id'] for r in rs).values())<=manifest['amazon']['selection_cap_per_component']
    output = {'status':'passed_structural_checks_with_provisional_film_identity',
              'checks':checks,'amazon':amazon_summary,'no_training':True,'no_model_scoring':True,'no_calibration':True,
              'limits':['film/title identity unavailable in supplied Amazon metadata',
                        'language is heuristic and Human label proxy',
                        'near candidate retrieval heuristic; no universal semantic-duplicate guarantee'],
              'manifest_sha256':digest(ROOT/'manifest.json'),'verifier_sha256':digest(Path(__file__))}
    output['ledger_sha256']=digest(ROOT/'group_ledger.jsonl')
    output['parent_ledger_sha256']=digest(BASE/'integrity-packed/group_ledger.jsonl')
    output['quota_shortfalls']=manifest['amazon']['shortfalls']
    with (ROOT/'verification.json').open('x',encoding='utf-8') as f:
        json.dump(output,f,ensure_ascii=False,indent=2);f.write('\n')
    print('PASS structural verification; film independence remains UNVERIFIED')
    print(json.dumps(amazon_summary,ensure_ascii=False))


if __name__=='__main__':
    main()
