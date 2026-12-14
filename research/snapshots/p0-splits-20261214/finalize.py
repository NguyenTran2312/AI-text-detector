"""Finalize P0: deterministic independent author assignment, no model scores.

The first feasibility pass assigns authors by majority to maximize retained rows,
but even before text filtering the minority calibration side has at most 68
authors. Independent seeded author assignment meets the requested quotas without
breaking product/document components. Preserve the first pass as evidence.
"""
from collections import Counter
from pathlib import Path
import gzip
import json
import importlib.metadata
import platform
import sys
import unicodedata
import prepare as p

BASE = Path(__file__).resolve().parent
ROOT = BASE / 'integrity-packed'
OUT = BASE / 'splits'


def role_for(key):
    return 'calibration' if int(p.priority(key+'/role'),16)%100<15 else 'final_reviews'


def main():
    assert not OUT.exists()
    parent = p.read(ROOT / 'manifest.json')
    amazon_cal_target = parent['raid_quotas_per_label_domain']['calibration']
    OUT.mkdir()
    protocol = dict(p.read(ROOT / 'protocol.json'))
    protocol.update({'revision':2,'parent_protocol_sha256':p.digest(ROOT/'protocol.json'),
        'amazon_roles':'independent SHA assignment of linked ASIN component and reviewer, each 15/85 calibration/final; quarantine crossing rows',
        'revision_basis':'IDs-only feasibility: majority-author rule supplies at most 68 calibration authors before filtering; no scores consulted',
        'raid_shortage_exact_rule':'calibration=min(100,max(1,floor(.4*minimum capacity))); final=min(150,minimum capacity-calibration)'})
    protocol['amazon_reserved'] = {'calibration_human':amazon_cal_target,'final_human':1000,'new_training_rows':0}
    protocol['amazon_selection_cap_per_component']=5
    protocol['component_cap_basis']='records target, not 1000 independent films; cap5 chosen from identity-only capacity, clustered reporting required'
    p.dump(OUT/'protocol.json',protocol)
    original = {role:[json.loads(l) for l in (ROOT/f'{role}.jsonl').open(encoding='utf-8')] for role in parent['files']}
    data = {role:[r for r in rows if r['dataset']!='amazon_2014'] for role,rows in original.items()}
    occupied = {r['group_id'] for rows in data.values() for r in rows}
    ledger = [json.loads(l) for l in (ROOT/'group_ledger.jsonl').open(encoding='utf-8')]
    allowed = {r['id']:r for r in ledger if r['kind']=='amazon' and not any(r[k] for k in ('exposed','protected_overlap','crowded','ambiguous')) and r['group_id'] not in occupied}
    pool = {'calibration':[],'final_reviews':[]}
    crossing = 0
    for _,raw in p.parse_gzip(BASE/'reviews_Amazon_Instant_Video_5.json.gz'):
        identity = json.dumps([raw.get('reviewerID'),raw.get('asin'),raw.get('unixReviewTime'),raw.get('reviewText')],ensure_ascii=False)
        rid='amazon/'+p.text_hash(identity)
        if rid not in allowed:
            continue
        root=allowed[rid]['group_id']
        product_role=role_for(root)
        author_role=role_for('reviewer/'+raw['reviewerID'])
        if product_role!=author_role:
            crossing+=1
            continue
        pool[product_role].append({'id':rid,'text':raw['reviewText'],'label':0,'group_id':root,
            'source':'reviews','generator':'human','dataset':'amazon_2014','family':None,
            'reviewer':raw['reviewerID'],'asin':raw['asin'],'label_basis':'human_proxy_pre_llm'})
    selected_amazon={}
    shortfalls={}
    for role,target in (('calibration',amazon_cal_target),('final_reviews',1000)):
        selected=[]; authors=set(); components=Counter(); exact=set()
        for r in sorted(pool[role],key=lambda x:p.priority(x['id'])):
            h=p.text_hash(p.norm(r['text']))
            if r['reviewer'] in authors or components[r['group_id']]>=protocol['amazon_selection_cap_per_component'] or h in exact:
                continue
            selected.append(r);authors.add(r['reviewer']);components[r['group_id']]+=1;exact.add(h)
            if len(selected)==target:
                break
        assert selected, (role,'no identity-disjoint data available')
        if len(selected)<target:
            shortfalls[role]={'target':target,'actual':len(selected),'reason':'identity/group constraints; no replacement or group splitting'}
        selected_amazon[role]=selected
        data[role].extend(selected)
    tokenizer=p._local_tokenizer(p.PACKAGE/'model/tokenizer')
    for selected in selected_amazon.values():
        for start in range(0,len(selected),128):
            batch=selected[start:start+128]
            enc=tokenizer([r['text'] for r in batch],add_special_tokens=False,truncation=True,max_length=254,return_offsets_mapping=True)
            for r,offsets in zip(batch,enc['offset_mapping']):
                end=offsets[-1][1] if offsets else 0
                r.update({'exact_sha256':p.text_hash(p.norm(r['text'])),'canonical_sha256':p.text_hash(p.canonical(r['text'])),
                          'prefix_sha256':p.text_hash(p.canonical(r['text'][:end]))})
    files={};statistics={};selected_ids=set();root_roles={}
    for role,rows in data.items():
        rows.sort(key=lambda r:p.priority(r['id']))
        with (OUT/f'{role}.jsonl').open('x',encoding='utf-8') as f:
            for r in rows:
                assert r['id'] not in selected_ids
                selected_ids.add(r['id'])
                assert root_roles.setdefault(r['group_id'],role)==role
                f.write(json.dumps(r,ensure_ascii=False)+'\n')
        files[role]=p.digest(OUT/f'{role}.jsonl')
        statistics[role]={'rows':len(rows),'Human':sum(r['label']==0 for r in rows),'AI':sum(r['label']==1 for r in rows),
            'groups':len({r['group_id'] for r in rows}),'amazon':sum(r['dataset']=='amazon_2014' for r in rows),
            'cells':[{'domain':d,'label':label,'n':sum(r['source']==d and r['label']==label for r in rows)} for d in p.DOMAINS for label in (0,1)],
            'generators_AI':dict(Counter(r['generator'] for r in rows if r['label']==1))}
        family_labels={}
        for r in rows:
            if r['dataset']=='raid_clean':family_labels.setdefault(r['family'],set()).add(r['label'])
        statistics[role]['raid_family_label_support']={
            'paired':sum(labels=={0,1} for labels in family_labels.values()),
            'Human_only':sum(labels=={0} for labels in family_labels.values()),
            'AI_only':sum(labels=={1} for labels in family_labels.values())}
    with (OUT/'group_ledger.jsonl').open('x',encoding='utf-8') as f:
        for r in ledger:
            r['selected']=r['id'] in selected_ids
            r['group_role']=root_roles.get(r['group_id'],'quarantine_or_reserve')
            f.write(json.dumps(r,ensure_ascii=False)+'\n')
    manifest=dict(parent)
    manifest.update({'revision':2,'parent_manifest_sha256':p.digest(ROOT/'manifest.json'),
        'preparation_script':'../finalize.py','script_sha256':p.digest(Path(__file__)),
        'dependency_scripts':{'../prepare.py':p.digest(BASE/'prepare.py'),'../prepare_packed.py':p.digest(BASE/'prepare_packed.py')},
        'download_manifest_sha256':p.digest(BASE/'download.json'),
        'protocol_sha256':p.digest(OUT/'protocol.json'),'files':files,'statistics':statistics,
        'integrity_sha256':p.digest(ROOT/'integrity.json'),'independent_verification_required':True})
    manifest['environment']={'python':sys.version,'platform':platform.platform(),'unicode_version':unicodedata.unidata_version,
        'packages':{name:importlib.metadata.version(name) for name in ('numpy','scikit-learn','tokenizers','transformers','torch')},
        'english_stop_words_sha256':p.text_hash(json.dumps(sorted(p.ENGLISH_STOP_WORDS)))}
    serving=p.read(p.PACKAGE/'serving.json')
    manifest['reference_inference_package']={'path':str(p.PACKAGE),'manifest_sha256':p.digest(p.PACKAGE/'serving.json'),
        'artifact_id':serving['artifact_id'],'model_hash':serving['model_hash'],'threshold_value':protocol['frozen_threshold']}
    manifest['amazon']=dict(parent['amazon'])
    manifest['amazon'].update({'assignment_eligible':{role:len(rs) for role,rs in pool.items()},
        'assignment_crossing_rows':crossing,'selected':{role:len(rs) for role,rs in selected_amazon.items()},
        'shortfalls':shortfalls,
        'selection_cap_per_component':protocol['amazon_selection_cap_per_component'],
        'author_claim':'independent seeded reviewer assignment; reviewerID-disjoint, one review/reviewer'})
    manifest['exclusions']={k:v for k,v in parent['exclusions'].items() if not k.startswith('amazon_assignment/')}
    manifest['exclusions']['amazon_assignment/reviewer_product_role_crossing']=crossing
    manifest['unselected_eligible_records']=parent['unselected_eligible_records']-sum(len(rs) for rs in selected_amazon.values())+sum(r['dataset']=='amazon_2014' for rs in original.values() for r in rs)
    p.dump(OUT/'manifest.json',manifest)
    print(json.dumps({'final_split_directory':str(OUT),'statistics':statistics,'amazon':manifest['amazon']},ensure_ascii=False))


if __name__=='__main__':
    main()
