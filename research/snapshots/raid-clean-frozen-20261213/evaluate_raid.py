"""Evaluate only the pre-frozen clean RAID cohort at the existing SemEval cutoff."""
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import csv
import json
import sys
import time

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
SOURCE = ROOT.parents[3] / 'AI-text-detector-domain-label'
sys.path.insert(0,str(SOURCE))
from src.artifacts import _file_sha256, read_json, write_json_atomic
from src.contracts import Record, ScoredRecord
from src.evaluate import evaluate_scores, _wilson_interval
from src.serving import FrozenGpuDetector
from src.serving_bundle import serving_code_hashes, runtime_dependencies


def main():
    assert not (ROOT/'scores.jsonl').exists() and not (ROOT/'results.json').exists()
    protocol = read_json(ROOT/'protocol.json')
    ui_baseline = read_json(ROOT/'ui_before_raid.json')['files']
    assert all(_file_sha256(SOURCE/name)==digest for name,digest in ui_baseline.items())
    assert _file_sha256(ROOT/'sample.jsonl') == protocol['sample_sha256']
    with (ROOT/'sample.jsonl').open(encoding='utf-8') as stream:
        samples = tuple(json.loads(line) for line in stream)
    assert len(samples) == 16000 and Counter(row['label'] for row in samples)=={0:8000,1:8000}
    assert len({row['source_id'] for row in samples if row['label']==1})==8000
    # Truth/metadata are kept outside the scorer. Only original generation text is input.
    inputs = tuple(Record(row['id'],row['text'],None,row['source_id']) for row in samples)
    truth = tuple(Record(row['id'],row['text'],row['label'],row['source_id'],row['domain'],row['model']) for row in samples)
    started = time.perf_counter()
    import torch
    torch.set_num_threads(4)
    detector = FrozenGpuDetector(RUNS/'local-gpu-inference-stage1-20261213/package')
    package = detector.package
    assert package.manifest['artifact_id']==protocol['artifact_id']
    assert package.threshold.value==protocol['threshold']==0.969521701335907
    assert serving_code_hashes()==package.manifest['code_hashes']
    assert runtime_dependencies()==package.manifest['dependencies']
    weights = _file_sha256(package.model_root/'detector.pt')
    threshold = _file_sha256(package.root/'threshold.json')
    predictions, token_metadata = [], []
    torch.cuda.reset_peak_memory_stats()
    scoring_start = time.perf_counter()
    with (ROOT/'scores.jsonl').open('x',encoding='utf-8',newline='\n') as stream:
        for offset in range(0,len(inputs),256):
            results = detector.predict_records(inputs[offset:offset+256])
            assert [row.id for row in results]==[row.id for row in inputs[offset:offset+256]]
            for row in results:
                stream.write(json.dumps(asdict(row),ensure_ascii=False,allow_nan=False)+'\n')
                predictions.append(ScoredRecord(row.id,row.score))
                token_metadata.append({'input_tokens':row.input_tokens,'processed_tokens':row.processed_tokens,'truncated':row.truncated})
            stream.flush()
            done=offset+len(results)
            elapsed=time.perf_counter()-scoring_start
            print(f'scored {done}/{len(inputs)} ({done/len(inputs):.1%}), elapsed {elapsed:.1f}s, rate {done/elapsed:.1f} rows/s',flush=True)
    scores=tuple(predictions)
    report=asdict(evaluate_scores(scores,truth,package.threshold,groups_trustworthy=True))
    # One AI record per original source family: this interval concerns the probe only.
    report['metrics']['recall_interval']=_wilson_interval(report['counts']['tp'],8000)
    groups={}
    for field in ('domain','model','decoding','repetition_penalty'):
        cells=defaultdict(list)
        for i,row in enumerate(samples):
            if field in ('model','decoding','repetition_penalty') and row['label']==0:
                continue
            cells[row[field]].append(i)
        groups[field]={}
        for key,indices in sorted(cells.items()):
            subset=asdict(evaluate_scores(tuple(scores[i] for i in indices),tuple(truth[i] for i in indices),package.threshold,groups_trustworthy=True))
            groups[field][key]={'n':len(indices),'counts':subset['counts'],'metrics':subset['metrics']}
    for field in ('truncation','length_tokens'):
        cells=defaultdict(list)
        for i,row in enumerate(token_metadata):
            n=row['input_tokens']
            key=str(row['truncated']) if field=='truncation' else 'under_50' if n<50 else '50_to_127' if n<128 else '128_to_256' if n<=256 else 'over_256'
            cells[key].append(i)
        groups[field]={key:asdict(evaluate_scores(tuple(scores[i] for i in indices),tuple(truth[i] for i in indices),package.threshold,groups_trustworthy=True)) for key,indices in sorted(cells.items())}
    assert _file_sha256(package.model_root/'detector.pt')==weights
    assert _file_sha256(package.root/'threshold.json')==threshold
    assert _file_sha256(ROOT/'sample.jsonl')==protocol['sample_sha256']
    assert all(_file_sha256(SOURCE/name)==digest for name,digest in ui_baseline.items())
    evidence={'status':'complete','created_at_utc':datetime.now(timezone.utc).isoformat(),
        'protocol_sha256':_file_sha256(ROOT/'protocol.json'),'sample_sha256':protocol['sample_sha256'],
        'scores_sha256':_file_sha256(ROOT/'scores.jsonl'),'evaluation_script_sha256':_file_sha256(Path(__file__)),
        'model_hash':package.manifest['model_hash'],'artifact_id':package.manifest['artifact_id'],
        'threshold':package.threshold.value,'weights_unchanged':True,'threshold_unchanged':True,
        'core_code_and_dependencies_unchanged':True,'report':report,'subgroups':groups,
        'token_metadata':{'truncated':sum(row['truncated'] for row in token_metadata),'rows':16000,
                          'min':min(row['input_tokens'] for row in token_metadata),'max':max(row['input_tokens'] for row in token_metadata)},
        'scoring_seconds':time.perf_counter()-scoring_start,'total_seconds':time.perf_counter()-started,
        'gpu':torch.cuda.get_device_name(0),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
        'no_training_or_recalibration':True,'official_hidden_test':False,
        'not_leaderboard_comparable':True,'SemEval_test_read':False,'UI_changed_before_evaluation':False,
        'precision_prevalence_note':'precision/PR-AUC apply to an artificial 50% AI probe, not real-world prevalence',
        'ranking_note':'AUCs and ROC FPR@95TPR are diagnostics only; no deployed threshold was selected or changed'}
    write_json_atomic(ROOT/'results.json',evidence)
    with (ROOT/'domain_summary.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['domain','human','AI','FPR','recall','precision','macro_f1'])
        writer.writeheader()
        for domain,cell in groups['domain'].items():
            m,c=cell['metrics'],cell['counts']
            writer.writerow({'domain':domain,'human':c['human_records'],'AI':c['machine_records'],'FPR':m['fpr'],'recall':m['tpr'],'precision':m['precision'],'macro_f1':m['macro_f1']})
    print('COMPLETE',json.dumps({k:report['metrics'][k] for k in ('accuracy','macro_f1','precision','tpr','fpr','roc_auc','average_precision')},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
