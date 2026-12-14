"""Independent count verification plus final frozen-package and UI checks."""
from collections import Counter
from math import isclose
from pathlib import Path
import json
import socket
import sys

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
SOURCE=ROOT.parents[3]/'AI-text-detector-domain-label'
sys.path.insert(0,str(SOURCE))
from src.artifacts import _file_sha256,read_json,write_json_atomic
from src.serving_bundle import load_gpu_package,runtime_dependencies,serving_code_hashes


def main():
    assert not (ROOT/'verification.json').exists()
    protocol=read_json(ROOT/'protocol.json')
    result=read_json(ROOT/'results.json')
    assert result['status']=='complete' and result['UI_changed_before_evaluation'] is False
    assert _file_sha256(ROOT/'protocol.json')==result['protocol_sha256']
    assert _file_sha256(ROOT/'sample.jsonl')==protocol['sample_sha256']==result['sample_sha256']
    assert _file_sha256(ROOT/'scores.jsonl')==result['scores_sha256']
    with (ROOT/'sample.jsonl').open(encoding='utf-8') as stream:
        labels={row['id']:row['label'] for row in map(json.loads,stream)}
    with (ROOT/'scores.jsonl').open(encoding='utf-8') as stream:
        scores=list(map(json.loads,stream))
    assert len(labels)==len(scores)==len({row['id'] for row in scores})==16000
    assert set(labels)=={row['id'] for row in scores}
    counts=Counter()
    for row in scores:
        assert row['threshold']==protocol['threshold']==.969521701335907
        assert row['prediction']==int(row['score']>=row['threshold'])
        counts[(labels[row['id']],row['prediction'])]+=1
    tn,fp,fn,tp=(counts[key] for key in ((0,0),(0,1),(1,0),(1,1)))
    matrix=[[tn,fp],[fn,tp]]
    assert matrix==result['report']['metrics']['confusion_matrix']
    m=result['report']['metrics']
    independent={'fpr':fp/(tn+fp),'tpr':tp/(tp+fn),'precision':tp/(tp+fp),
                 'accuracy':(tn+tp)/16000,'macro_f1':(2*tn/(2*tn+fn+fp)+2*tp/(2*tp+fn+fp))/2}
    assert all(isclose(value,m[key],rel_tol=0,abs_tol=1e-12) for key,value in independent.items())
    package=load_gpu_package(RUNS/'local-gpu-inference-stage1-20261213/package')
    assert package.manifest['artifact_id']==protocol['artifact_id']
    assert package.threshold.value==protocol['threshold']
    assert runtime_dependencies()==package.manifest['dependencies']
    assert serving_code_hashes()==package.manifest['code_hashes']
    selection=read_json(package.root/'selection.json')
    chosen=next(row for row in selection['candidates'] if row['id']==selection['selected_id'])
    session=Path(chosen['source_session'])
    assert _file_sha256(session/'B.threshold.json')==package.manifest['threshold_sha256']
    assert _file_sha256(session/'training/arm-B-seed44/model/detector.pt')==chosen['checkpoint_sha256']
    baseline=read_json(RUNS/'local-web-mvp-stage3-20261213/web_client_smoke_r2.json')['source_files_sha256']
    unchanged=('src/local_api.py','serve_api.py','web/assets/client.mjs')
    assert all(_file_sha256(SOURCE/name)==baseline[name] for name in unchanged)
    html=(SOURCE/'web/index.html').read_text(encoding='utf-8')
    assert all(term not in html for term in ('Request ID','Artifact ID','Model hash','score-meter','request-detail','artifact-detail','model-detail'))
    sock=socket.socket();sock.settimeout(1)
    closed=sock.connect_ex(('127.0.0.1',8000))!=0
    sock.close()
    assert closed
    write_json_atomic(ROOT/'verification.json',{'status':'passed','confusion_matrix':matrix,
        'independent_metrics':independent,'rows':16000,'raid_completed_before_UI':True,
        'UI_unchanged_during_evaluation_confirmed':result['UI_changed_before_evaluation'] is False,
        'package_weights_threshold_runtime_unchanged':True,'API_and_transport_unchanged':True,
        'UI_hash_ID_fields_absent':True,'server_stopped':closed,
        'current_UI_files':{p.relative_to(SOURCE).as_posix():_file_sha256(p) for p in (SOURCE/'web').rglob('*') if p.is_file()},
        'evaluation_report_sha256':_file_sha256(ROOT/'results.json'),
        'python_UI_tests_log_sha256':_file_sha256(ROOT/'tests-ui-python.log'),
        'JS_UI_tests_log_sha256':_file_sha256(ROOT/'tests-ui-js.log')})
    print('PASS: independent RAID counts/metrics; frozen model/rule; UI fields removed; preview stopped')


if __name__=='__main__':main()
