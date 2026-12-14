"""Score-blind external RAID probe: balanced labels/domains, diverse AI generators."""
from collections import Counter, defaultdict
from hashlib import sha256
import csv
import json
from pathlib import Path
import sys
import unicodedata

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
SOURCE = ROOT.parents[3] / 'AI-text-detector-domain-label'
sys.path.insert(0, str(SOURCE))
from src.artifacts import _file_sha256, _json_sha256, read_json, write_json_atomic
from src.pipeline import load_prepared
from src.serving_bundle import load_gpu_package

DOMAINS = ('abstracts','books','news','poetry','recipes','reddit','reviews','wiki')
FIELDS = ('id','adv_source_id','source_id','model','decoding','repetition_penalty','attack','domain','title','prompt','generation')
SEED = 42


def normalized(text):
    # Used ONLY for overlap/deduplication. Original text is always scored unchanged.
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def fingerprint(text):
    return sha256(normalized(text).encode('utf-8')).hexdigest()


def priority(value):
    return sha256(f'raid-clean-probe-v1|{SEED}|{value}'.encode('utf-8')).hexdigest()


def allocate(total, caps):
    if total < 0 or sum(caps.values()) < total:
        raise ValueError('insufficient distinct eligible data for the requested sample')
    result = dict.fromkeys(sorted(caps), 0)
    while total:
        for key in result:
            if total and result[key] < caps[key]:
                result[key] += 1
                total -= 1
    return result


def csv_rows():
    csv.field_size_limit(64*1024*1024)
    with (ROOT/'train_none.csv').open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames) != FIELDS:
            raise ValueError('unexpected RAID CSV schema')
        yield from reader


def main():
    assert not (ROOT/'sample.jsonl').exists() and not (ROOT/'protocol.json').exists()
    download = read_json(ROOT/'download.json')
    assert _file_sha256(ROOT/'train_none.csv') == download['sha256']
    bundle = load_gpu_package(RUNS/'local-gpu-inference-stage1-20261213/package')
    assert bundle.manifest['selected_id'] == 'B-seed44'
    assert bundle.threshold.value == 0.969521701335907
    native = read_json(bundle.model_root/'protocol.json')
    development = load_prepared(RUNS/'semeval2024-local-20261212/prepared', ('train','validation','calibration'))
    assert _json_sha256(development.manifest) == native['data_manifest_sha256']
    dev_keys = {fingerprint(row.text) for row in development.records}
    print('development overlap index ready:',len(development.records),'records',flush=True)

    metadata, seen_ids = [], set()
    source_domains, text_labels, canonical = {}, {}, {}
    overlap_families, overlap_rows = set(), 0
    raw_cells, invalid = Counter(), Counter()
    for index, row in enumerate(csv_rows()):
        if row['id'] in seen_ids:
            raise ValueError('duplicate RAID record IDs')
        seen_ids.add(row['id'])
        if (row.get(None) is not None or not row['id'] or not row['source_id'] or not row['model']
                or row['domain'] not in DOMAINS or row['attack'] != 'none'
                or not isinstance(row['generation'],str) or not row['generation'].strip()):
            invalid['invalid_row'] += 1
            continue
        label = int(row['model'] != 'human')
        if label and (row['decoding'] not in ('greedy','sampling') or row['repetition_penalty'] not in ('yes','no')):
            invalid['invalid_generation_metadata'] += 1
            continue
        source = row['source_id']
        if source in source_domains and source_domains[source] != row['domain']:
            raise ValueError('a source family spans inconsistent domains')
        source_domains[source] = row['domain']
        key = fingerprint(row['generation'])
        if key in dev_keys:
            overlap_families.add(source)
            overlap_rows += 1
        text_labels[key] = text_labels.get(key,0) | (1 << label)
        rank = priority(row['id'])
        previous = canonical.get(key)
        if previous is None or rank < previous[0]:
            canonical[key] = (rank, row['id'])
        meta = {'id':row['id'],'source_id':source,'model':row['model'],'label':label,
                'domain':row['domain'],'decoding':row['decoding'],'repetition_penalty':row['repetition_penalty'],
                'normalized_sha256':key,'rank':rank,'chars':len(row['generation'])}
        metadata.append(meta)
        raw_cells[(label,row['domain'],row['model'],row['decoding'],row['repetition_penalty'])] += 1
        if index and index%50_000 == 0:
            print('inventory rows',index,flush=True)

    rejected, eligible = Counter(), []
    for row in metadata:
        if row['source_id'] in overlap_families:
            rejected['development_overlap_family'] += 1
        elif text_labels[row['normalized_sha256']] == 3:
            rejected['conflicting_labels_same_normalized_text'] += 1
        elif canonical[row['normalized_sha256']][1] != row['id']:
            rejected['duplicate_normalized_text'] += 1
        else:
            eligible.append(row)
    by_label_domain = defaultdict(list)
    for row in eligible:
        by_label_domain[(row['label'],row['domain'])].append(row)
    caps = {domain:min(len({r['source_id'] for r in by_label_domain[(0,domain)]}),len({r['source_id'] for r in by_label_domain[(1,domain)]})) for domain in DOMAINS}
    write_json_atomic(ROOT/'pool_inventory.json',{
        'raw_rows':len(seen_ids),'eligible_rows':len(eligible),'invalid':dict(invalid),
        'excluded':dict(rejected),'overlap_rows':overlap_rows,'overlap_families':len(overlap_families),
        'label_counts':dict(Counter(row['label'] for row in eligible)),
        'max_paired_capacity_by_domain':caps,
        'models':sorted({row['model'] for row in eligible}),
        'raw_cells':[{'label':k[0],'domain':k[1],'model':k[2],'decoding':k[3],'repetition_penalty':k[4],'n':v} for k,v in sorted(raw_cells.items())]})
    domain_quota = allocate(8000,caps)
    selected, used_sources, target_cells, actual_cells = [], set(), {}, Counter()
    for domain in DOMAINS:
        human = sorted(by_label_domain[(0,domain)],key=lambda row:row['rank'])
        chosen_human, human_sources = [], set()
        for row in human:
            if row['source_id'] not in human_sources and len(chosen_human)<domain_quota[domain]:
                chosen_human.append(row)
                human_sources.add(row['source_id'])
        if len(chosen_human)!=domain_quota[domain]:
            raise ValueError('human family quota cannot be satisfied without replacement')
        selected.extend(chosen_human)
        ai = by_label_domain[(1,domain)]
        models = sorted({row['model'] for row in ai})
        model_quota = allocate(domain_quota[domain],{model:len({row['source_id'] for row in ai if row['model']==model}) for model in models})
        pools = defaultdict(list)
        for row in ai:
            pools[(row['model'],row['decoding'],row['repetition_penalty'])].append(row)
        cells = {}
        for model in models:
            configs = {cell:len({row['source_id'] for row in pool}) for cell,pool in pools.items() if cell[0]==model}
            cells.update(allocate(model_quota[model],configs))
        ai_selected = []
        for cell in sorted(cells,key=lambda cell:(len(pools[cell])/max(cells[cell],1),cell)):
            target_cells['|'.join((domain,*cell))] = cells[cell]
            for row in sorted(pools[cell],key=lambda row:row['rank']):
                if actual_cells[(domain,*cell)] >= cells[cell]:
                    break
                if row['source_id'] not in used_sources:
                    ai_selected.append(row)
                    used_sources.add(row['source_id'])
                    actual_cells[(domain,*cell)] += 1
        # Score-blind fallback for sparse config cells: fill within the same domain,
        # prioritizing generators with the largest remaining requested deficit.
        pending = sorted(ai,key=lambda row:row['rank'])
        while len(ai_selected)<domain_quota[domain]:
            counts = Counter(row['model'] for row in ai_selected)
            available = [row for row in pending if row['source_id'] not in used_sources]
            if not available:
                raise ValueError('AI family quota cannot be satisfied')
            row = min(available,key=lambda row:(counts[row['model']]-model_quota[row['model']],row['rank']))
            ai_selected.append(row)
            used_sources.add(row['source_id'])
            actual_cells[(domain,row['model'],row['decoding'],row['repetition_penalty'])] += 1
        selected.extend(ai_selected)
    selected.sort(key=lambda row:row['rank'])
    assert len(selected)==16000 and Counter(row['label'] for row in selected)=={0:8000,1:8000}
    assert len({row['id'] for row in selected})==16000
    assert len({row['normalized_sha256'] for row in selected})==16000
    assert not ({row['source_id'] for row in selected}&overlap_families)
    wanted = {row['id'] for row in selected}
    texts = {row['id']:row['generation'] for row in csv_rows() if row['id'] in wanted}
    with (ROOT/'sample.jsonl').open('x',encoding='utf-8',newline='\n') as stream:
        for row in selected:
            stream.write(json.dumps({**row,'text':texts[row['id']]},ensure_ascii=False,allow_nan=False)+'\n')
    inventory = {'raw_records':len(seen_ids),'raw_valid_metadata':len(metadata),'invalid':dict(invalid),
        'raw_cells':[{'label':k[0],'domain':k[1],'model':k[2],'decoding':k[3],'repetition_penalty':k[4],'n':v} for k,v in sorted(raw_cells.items())],
        'development_records_indexed':len(development.records),'overlap_rows':overlap_rows,
        'overlap_source_families':len(overlap_families),'rejected':dict(rejected),'eligible_rows':len(eligible),
        'distinct_families':len(source_domains),'selected_domain_label_counts':[
            {'domain':domain,'human':sum(r['domain']==domain and r['label']==0 for r in selected),
             'AI':sum(r['domain']==domain and r['label']==1 for r in selected)} for domain in DOMAINS]}
    write_json_atomic(ROOT/'inventory.json',inventory)
    protocol = {'version':1,'scope':'RAID labeled public train_none external clean stratified probe',
        'selection_seed':SEED,'selection':'deterministic SHA256 priorities; no predictions used',
        'size':16000,'human':8000,'AI':8000,'domain_quota_per_label':domain_quota,
        'AI_balance':'domain then generator then available decoding/repetition cells; max one AI per source family',
        'target_AI_cells':target_cells,'actual_AI_cells':{'|'.join(k):v for k,v in sorted(actual_cells.items())},
        'dedup':'NFKC/casefold/whitespace for eligibility ONLY; canonical min priority; conflicting labels excluded',
        'leakage':'exclude complete RAID source families with normalized text overlap against SemEval train/validation/calibration',
        'unverified_leakage':'no exhaustive semantic/near-duplicate or backbone pretraining contamination audit',
        'text_input':'original generation field, unchanged; native max_len 256 truncation',
        'data_sha256':download['sha256'],'sample_sha256':_file_sha256(ROOT/'sample.jsonl'),
        'prepare_script_sha256':_file_sha256(Path(__file__)),'artifact_id':bundle.manifest['artifact_id'],
        'model_hash':bundle.manifest['model_hash'],'threshold':bundle.threshold.value,
        'threshold_sha256':bundle.manifest['threshold_sha256'],'runtime':bundle.manifest['runtime'],
        'evaluation_only':True,'tuning_or_calibration_on_raid':False,'official_hidden_test':False,
        'adversarial_attacks_included':False,'base_rate':.5,'UI_modified_before_scoring':False,
        'primary_metrics':['fpr','recall','precision','accuracy','macro_f1','AI_f1','ROC_AUC','PR_AUC'],
        'subgroups':['domain','generator','decoding','repetition_penalty','truncation','text_length'],
        'not_leaderboard_comparable':'official protocol can fit per-domain thresholds on RAID; this probe keeps the old SemEval threshold',
        'development_split_hashes':{role:development.manifest['split_hashes'][role] for role in ('train','validation','calibration')}}
    write_json_atomic(ROOT/'protocol.json',protocol)
    print('SAMPLE FROZEN',len(selected),'rows; quotas',domain_quota,flush=True)
    print('excluded',dict(rejected),flush=True)


if __name__ == '__main__':
    main()
