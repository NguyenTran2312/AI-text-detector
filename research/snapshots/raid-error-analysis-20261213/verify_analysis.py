"""Independent saved-score checks; never construct/run a detector."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
SOURCE = ROOT.parents[3] / 'AI-text-detector-domain-label'
sys.path.insert(0, str(SOURCE))
from src.serving_bundle import load_gpu_package


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    target = ROOT / 'verification.json'
    assert not target.exists()
    analysis = read(ROOT / 'analysis.json')
    raid = RUNS / 'raid-clean-frozen-20261213'
    for name, expected in analysis['inputs'].items():
        assert digest(raid / name) == expected
    assert digest(ROOT / 'analyze.py') == analysis['script_sha256']
    package = load_gpu_package(RUNS / 'local-gpu-inference-stage1-20261213' / 'package')
    result = read(raid / 'results.json')
    assert package.manifest['model_hash'] == result['model_hash']
    assert package.manifest['artifact_id'] == result['artifact_id']
    assert package.threshold.value == result['threshold'] == analysis['threshold_unchanged']
    prior = read(raid / 'verification.json')
    for name, expected in prior['current_UI_files'].items():
        assert digest(SOURCE / name) == expected
    samples = [json.loads(line) for line in (raid / 'sample.jsonl').open(encoding='utf-8')]
    scores = {s['id']: s for s in map(json.loads, (raid / 'scores.jsonl').open(encoding='utf-8'))}
    assert len(samples) == len(scores) == 16000
    counts = Counter()
    for row in samples:
        s = scores[row['id']]
        assert s['prediction'] == int(s['score'] >= package.threshold.value)
        assert s['model_hash'] == result['model_hash']
        counts[row['label'], s['prediction']] += 1
    assert counts == Counter({(0, 0): 4318, (0, 1): 3682, (1, 0): 2733, (1, 1): 5267})
    assert sum(x['fp'] for x in analysis['domains'].values()) == 3682
    assert sum(x['fn'] for x in analysis['domains'].values()) == 2733
    assert sum(x['fn'] for x in analysis['generators'].values()) == 2733
    assert sum(x['human'] for x in analysis['domains'].values()) == 8000
    assert sum(x['AI'] for x in analysis['generators'].values()) == 8000
    assert sum(x['n'] for x in analysis['buckets']['truncated'].values()) == 16000
    assert sum(x['eligible_human_families_not_in_current_probe'] for x in analysis['remaining_public_capacity'].values()) == 2271
    assert analysis['remaining_public_capacity']['reviews']['eligible_human_families_not_in_current_probe'] == 0
    assert len({r['source_id'] for r in samples}) == 11056
    cases = [json.loads(l) for l in (ROOT / 'review_cases.jsonl').open(encoding='utf-8')]
    assert len(cases) == len({r['id'] for r in cases}) == 48
    for row in cases:
        assert row['score'] == scores[row['id']]['score']
    report = SOURCE / 'docs/review/RAID_ERROR_ANALYSIS_AND_IMPROVEMENT_PLAN.md'
    assert report.is_file()
    output = {'status': 'passed', 'checks': [
        'protected saved scores/cohort/protocol/results unchanged',
        'GPU package all member hashes/lineage/threshold/selection verified without model construction',
        'same model/threshold bound to all saved predictions',
        'UI files unchanged since previous verification',
        'independent confusion counts and subgroup sums',
        'source-family capacity and unique diagnostic cases',
    ], 'rows': len(samples), 'manual_cases': len(cases), 'no_training': True,
        'no_new_model_inference': True, 'no_threshold_search': True,
        'report_sha256': digest(report), 'analysis_sha256': digest(ROOT / 'analysis.json'),
        'verification_script_sha256': digest(Path(__file__))}
    with target.open('x', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print('PASS: 16000 saved predictions, 48 diagnostic cases, frozen package and UI unchanged')


if __name__ == '__main__':
    main()
