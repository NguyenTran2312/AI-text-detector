"""Read saved scores only; tokenize for diagnostics, never run/fix a detector."""
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
RAID=RUNS/'raid-clean-frozen-20261213'
SOURCE=ROOT.parents[3]/'AI-text-detector-domain-label'
sys.path.insert(0,str(SOURCE))
import numpy as np
from sklearn.metrics import roc_auc_score
from src.artifacts import _file_sha256,read_json,write_json_atomic
from src.inference import _local_tokenizer
from src.pipeline import load_prepared

CUTOFF=.969521701335907
DOMAINS=('abstracts','books','news','poetry','recipes','reddit','reviews','wiki')


def norm(text): return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())
def key(text):
    from hashlib import sha256
    return sha256(norm(text).encode('utf-8')).hexdigest()
def rank(value):
    from hashlib import sha256
    return sha256(f'raid-clean-probe-v1|42|{value}'.encode()).hexdigest()
def length_bin(n):
    return '0-49' if n<50 else '50-127' if n<128 else '128-256' if n<=256 else '257-511' if n<512 else '512+'
def summary(rows):
    human=[r for r in rows if r['label']==0];ai=[r for r in rows if r['label']==1]
    fp=sum(r['prediction']==1 for r in human);tp=sum(r['prediction']==1 for r in ai)
    values=[r['score'] for r in rows]
    result={'n':len(rows),'human':len(human),'AI':len(ai),'fp':fp,'fn':len(ai)-tp,'tp':tp,'tn':len(human)-fp,
        'fpr':fp/len(human) if human else None,'recall':tp/len(ai) if ai else None,
        'auc':float(roc_auc_score([r['label'] for r in rows],values)) if human and ai else None}
    for label,data in (('human',human),('AI',ai)):
        result[label+'_score_quantiles']={str(q):float(np.quantile([r['score'] for r in data],q)) for q in (.1,.25,.5,.75,.9,.95)} if data else {}
    return result


def features(text):
    words=re.findall(r"\b[\w']+\b",text)
    return {'words':len(words),'newlines':text.count('\n'),'quote_chars':sum(text.count(c) for c in '\"“”'),
        'has_url':bool(re.search(r'https?://|www\.',text,re.I)),
        'first_person':len(re.findall(r'\b(?:I|my|me|we|our|us)\b',text,re.I)),
        'preamble':bool(re.match(r'\s*(?:as an ai|as a language model|sure[,!]|here (?:is|are)\b)',text,re.I)),
        'digit_ratio':sum(c.isdigit() for c in text)/max(1,len(text)),
        'uppercase_ratio':sum(c.isupper() for c in text)/max(1,sum(c.isalpha() for c in text))}


def main():
    assert not (ROOT/'analysis.json').exists()
    result=read_json(RAID/'results.json');protocol=read_json(RAID/'protocol.json')
    assert result['status']=='complete' and result['threshold']==CUTOFF
    protected={RAID/name:_file_sha256(RAID/name) for name in ('scores.jsonl','sample.jsonl','results.json','protocol.json')}
    assert protected[RAID/'sample.jsonl']==protocol['sample_sha256']
    assert protected[RAID/'scores.jsonl']==result['scores_sha256']
    samples=[json.loads(line) for line in (RAID/'sample.jsonl').open(encoding='utf-8')]
    scores={r['id']:r for r in map(json.loads,(RAID/'scores.jsonl').open(encoding='utf-8'))}
    assert len(samples)==len(scores)==16000
    rows=[]
    for sample in samples:
        s=scores[sample['id']]
        assert s['prediction']==int(s['score']>=CUTOFF)
        rows.append({**sample,**s,'length_bin':length_bin(s['input_tokens'])})
    domains={d:summary([r for r in rows if r['domain']==d]) for d in DOMAINS}
    generators=sorted({r['model'] for r in rows if r['label']==1})
    matrix={m:{d:summary([r for r in rows if r['domain']==d and r['model']==m]) for d in DOMAINS} for m in generators}
    gen_summary={}
    for model in generators:
        ai=[r for r in rows if r['label']==1 and r['model']==model]
        per_domain_auc=[roc_auc_score([r['label'] for r in rows if r['domain']==d and (r['label']==0 or r['model']==model)],
                                     [r['score'] for r in rows if r['domain']==d and (r['label']==0 or r['model']==model)]) for d in DOMAINS]
        gen_summary[model]={**summary(ai),'domain_standardized_recall':float(np.mean([matrix[model][d]['recall'] for d in DOMAINS])),
                            'mean_within_domain_auc':float(np.mean(per_domain_auc))}
    buckets={}
    for field in ('truncated','length_bin','decoding','repetition_penalty'):
        keys=sorted({str(r[field]) for r in rows if field in ('truncated','length_bin') or r['label']==1})
        buckets[field]={k:summary([r for r in rows if str(r[field])==k and (field in ('truncated','length_bin') or r['label']==1)]) for k in keys}
    domain_length={d:{b:summary([r for r in rows if r['domain']==d and r['length_bin']==b]) for b in sorted({r['length_bin'] for r in rows})} for d in DOMAINS}
    standardized={}
    for d in DOMAINS:
        common=[b for b in domain_length[d] if domain_length[d][b]['human']>=30 and domain_length['abstracts'][b]['human']>=30]
        if common:
            total=sum(domain_length['abstracts'][b]['human'] for b in common)
            weights={b:domain_length['abstracts'][b]['human']/total for b in common}
            standardized[d]={'bins':common,'weights_from_abstracts':weights,
                'domain_fpr':sum(weights[b]*domain_length[d][b]['fpr'] for b in common),
                'abstract_fpr':sum(weights[b]*domain_length['abstracts'][b]['fpr'] for b in common),
                'domain_human_coverage':sum(domain_length[d][b]['human'] for b in common)/domains[d]['human']}
    development=load_prepared(RUNS/'semeval2024-local-20261212/prepared',('train','validation','calibration'))
    tokenizer=_local_tokenizer(RUNS/'local-gpu-inference-stage1-20261213/package/model/tokenizer')
    print('tokenizer loaded; extracting only model-visible prefixes, no model inference',flush=True)
    for offset in range(0,len(rows),128):
        batch=rows[offset:offset+128]
        encoded=tokenizer([r['text'] for r in batch],add_special_tokens=True,truncation=True,max_length=256,padding=False,return_offsets_mapping=True,verbose=False)
        for row,offsets in zip(batch,encoded['offset_mapping'],strict=True):
            end=max(pair[1] for pair in offsets)
            row['visible_prefix']=row['text'][:end]
            row['features']=features(row['visible_prefix'])
    dev_rows=[]
    role_by_id={record_id:role for role,ids in development.split_ids.items() for record_id in ids}
    for offset in range(0,len(development.records),128):
        batch=development.records[offset:offset+128]
        encoded=tokenizer([r.text for r in batch],add_special_tokens=True,truncation=False,padding=False,verbose=False)
        for row,tokens in zip(batch,encoded['input_ids'],strict=True):
            dev_rows.append({'id':row.id,'label':row.label,'source':row.source,'generator':row.generator,
                             'role':role_by_id[row.id],'input_tokens':len(tokens),'truncated':len(tokens)>256})
    train=[r for r in dev_rows if r['role']=='train']
    train_counts=[{'source':source,'Human':sum(r['source']==source and r['label']==0 for r in train),
                  'AI':sum(r['source']==source and r['label']==1 for r in train)} for source in sorted({r['source'] for r in train})]
    selected=read_json(RUNS/'local-gpu-inference-stage1-20261213/package/selection.json')
    choice=next(r for r in selected['candidates'] if r['id']==selected['selected_id'])
    session=Path(choice['source_session'])
    development_scores={}
    for role in ('validation','calibration'):
        saved=read_json(session/f'B.{role}.json')
        assert saved['model_hash']==protocol['model_hash']
        index={r['id']:r['score'] for r in saved['scores']}
        cohort=[{**r,'score':index[r['id']],'prediction':int(index[r['id']]>=CUTOFF)} for r in dev_rows if r['role']==role]
        development_scores[role]={'overall':summary(cohort),'domains':{d:summary([r for r in cohort if r['source']==d]) for d in sorted({r['source'] for r in cohort})}}
    print('development diagnostics complete',flush=True)
    # Manual-review cohort: 2 FP + 2 FN per domain (far and near cutoff), with TN/TP controls.
    cases=[]
    for domain in DOMAINS:
        for label,pred,name in ((0,1,'FP'),(1,0,'FN')):
            candidates=[r for r in rows if r['domain']==domain and r['label']==label and r['prediction']==pred]
            far=min(candidates,key=lambda r:(-abs(r['score']-CUTOFF),r['id']))
            near=min(candidates,key=lambda r:(abs(r['score']-CUTOFF),r['id']))
            for selection,row in (('far',far),('near',near)):
                cases.append({'domain':domain,'type':name,'selection':selection,'generator':row['model'],
                    'score':row['score'],'input_tokens':row['input_tokens'],'truncated':row['truncated'],
                    'features':row['features'],'visible_prefix':row['visible_prefix'],'id':row['id']})
        for label,pred,name in ((0,0,'TN'),(1,1,'TP')):
            candidates=[r for r in rows if r['domain']==domain and r['label']==label and r['prediction']==pred]
            row=min(candidates,key=lambda r:(abs(r['input_tokens']-256),r['id']))
            cases.append({'domain':domain,'type':name,'selection':'length_control','generator':row['model'],
                'score':row['score'],'input_tokens':row['input_tokens'],'truncated':row['truncated'],
                'features':row['features'],'visible_prefix':row['visible_prefix'],'id':row['id']})
    with (ROOT/'review_cases.jsonl').open('x',encoding='utf-8') as stream:
        for row in cases: stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    feature_summary={}
    for d in DOMAINS:
        feature_summary[d]={}
        for label,pred,name in ((0,1,'FP'),(0,0,'TN'),(1,0,'FN'),(1,1,'TP')):
            subset=[r for r in rows if r['domain']==d and r['label']==label and r['prediction']==pred]
            feature_summary[d][name]={'n':len(subset),**{key:float(np.mean([r['features'][key] for r in subset])) for key in rows[0]['features']}}
    # Family-level remaining-capacity audit, never score unused data or inspect it manually.
    print('auditing remaining public source-family capacity',flush=True)
    csv.field_size_limit(64*1024*1024)
    all_families=defaultdict(set);human_meta=[];canonical={};masks={};overlap=set()
    dev_keys={key(r.text) for r in development.records}
    exposed={r['source_id'] for r in rows}
    with (RAID/'train_none.csv').open(encoding='utf-8',newline='') as stream:
        for raw in csv.DictReader(stream):
            if raw['domain'] not in DOMAINS or raw['attack']!='none': continue
            source=raw['source_id'];domain=raw['domain'];label=int(raw['model']!='human');digest=key(raw['generation'])
            all_families[domain].add(source)
            if digest in dev_keys: overlap.add(source)
            masks[digest]=masks.get(digest,0)|(1<<label)
            current=(rank(raw['id']),raw['id'])
            if digest not in canonical or current<canonical[digest]: canonical[digest]=current
            if label==0: human_meta.append((domain,source,raw['id'],digest))
    remaining={}
    for d in DOMAINS:
        raw_human={source for domain,source,_,_ in human_meta if domain==d}
        eligible={source for domain,source,record_id,digest in human_meta if domain==d and source not in overlap and masks[digest]!=3 and canonical[digest][1]==record_id}
        remaining[d]={'raw_source_families':len(all_families[d]),'raw_human_families':len(raw_human),
            'cohort_exposed_families':len(all_families[d]&exposed),
            'unscored_raw_families':len(all_families[d]-exposed),
            'eligible_human_families_not_in_current_probe':len(eligible-exposed)}
    fp=[r for r in rows if r['label']==0 and r['prediction']==1]
    distribution={'FP_share_score_at_least_099':sum(r['score']>=.99 for r in fp)/len(fp),
        'FP_share_score_at_least_0999':sum(r['score']>=.999 for r in fp)/len(fp),
        'within_1e5_cutoff':sum(abs(r['score']-CUTOFF)<=1e-5 for r in rows),
        'within_001_cutoff':sum(abs(r['score']-CUTOFF)<=.01 for r in rows)}
    dev_lengths={role:{str(label):{'n':len([r for r in dev_rows if r['role']==role and r['label']==label]),
        'token_quantiles':np.quantile([r['input_tokens'] for r in dev_rows if r['role']==role and r['label']==label],[.1,.5,.9]).tolist(),
        'truncated_fraction':float(np.mean([r['truncated'] for r in dev_rows if r['role']==role and r['label']==label]))} for label in (0,1)} for role in ('train','validation','calibration')}
    output={'status':'complete','threshold_unchanged':CUTOFF,'scope':'saved-score diagnostics; no model inference, training or threshold search',
        'overall':summary(rows),'domains':domains,'generator_domain':matrix,'generators':gen_summary,
        'buckets':buckets,'domain_length':domain_length,'length_standardized_against_abstracts':standardized,
        'development':development_scores,'train_domain_label':train_counts,'train_generators':dict(Counter(r['generator'] for r in train if r['label']==1)),
        'development_lengths':dev_lengths,'visible_prefix_feature_summary':feature_summary,'remaining_public_capacity':remaining,
        'score_distribution':distribution,'manual_cases':len(cases),'review_selection':'diagnostic extremes/near cutoff plus controls; not representative frequency sample',
        'domain_mean_AUC':float(np.mean([v['auc'] for v in domains.values()])),
        'inputs':{p.name:digest for p,digest in protected.items()},'script_sha256':_file_sha256(Path(__file__))}
    for path,digest in protected.items(): assert _file_sha256(path)==digest
    write_json_atomic(ROOT/'analysis.json',output)
    with (ROOT/'generator_domain_recall.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['generator',*DOMAINS])
        for model in generators:writer.writerow([model,*[matrix[model][d]['recall'] for d in DOMAINS]])
    print('COMPLETE saved-score error analysis; original evidence unchanged',flush=True)


if __name__=='__main__':main()
