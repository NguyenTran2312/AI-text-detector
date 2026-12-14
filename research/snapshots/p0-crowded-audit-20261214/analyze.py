"""Audit only: reconstruct Amazon-local sketch lower bounds, never recreate splits.

No detector scoring, training, threshold fitting, new downloads or dependency installs.
Manual cases are quarantined records outside every currently selected role.
"""
from collections import Counter, defaultdict
from hashlib import blake2b, sha256
import gzip
import heapq
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parent
P0=ROOT.parent/'p0-splits-20261214'
sys.path.insert(0,str(P0))
import prepare as p


def words(text):return len(re.findall(r'\w+',text))
def word_bin(n):return '<20' if n<20 else '20-49' if n<50 else '50-99' if n<100 else '100-199' if n<200 else '200+'
def volume_bin(n):return '5-9' if n<10 else '10-19' if n<20 else '20-49' if n<50 else '50-99' if n<100 else '100+'
def rank(value):return sha256(('crowd-audit-v1|42|'+value).encode()).hexdigest()
def fraction(a,b):return a/b if b else None


def main():
    assert not (ROOT/'protocol.json').exists()
    p.dump(ROOT/'protocol.json',{'date_local':'2026-12-14','scope':'diagnostic audit only, no new split or model scores',
        'bucket_scope':'Amazon quality-eligible, unique full/prefix views; local counts are lower bounds on original global buckets',
        'manual_cases':'20 deterministic stratified quarantine examples plus up to eight diagnostic witness pairs; exclude selected record/reviewer/ASIN identities',
        'manual_cases_are_not_representative':'do not extrapolate certified no-leakage rate',
        'view_recipe':'same canonical word trigrams, bottom12 blake2b64, minimum16 shingles, max_bucket512, local 254-content-token tokenizer prefix',
        'protected_semEval_test_text':'not opened for manual error analysis in this audit',
        'global_bucket_keys_missing':'original integrity artifact stores counts/links but not crowded keys or direct-trigger ledger'})
    manifest=p.read(P0/'splits/manifest.json')
    verification=p.read(P0/'splits/verification.json')
    assert verification['manifest_sha256']==p.digest(P0/'splits/manifest.json')
    protected=[P0/'current.json',P0/'splits/manifest.json',P0/'splits/protocol.json',P0/'splits/verification.json',
        P0/'splits/group_ledger.jsonl',P0/'integrity-packed/integrity.json',P0/'integrity-packed/group_ledger.jsonl',
        *(P0/'splits'/f'{role}.jsonl' for role in manifest['files']),
        P0/'reviews_Amazon_Instant_Video_5.json.gz',P0/'meta_Amazon_Instant_Video.json.gz']
    before={str(path):p.digest(path) for path in protected}
    package=p.load_gpu_package(p.PACKAGE)
    assert package.threshold.value==.969521701335907
    ledger=[json.loads(l) for l in (P0/'integrity-packed/group_ledger.jsonl').open(encoding='utf-8')]
    by_id={r['id']:r for r in ledger}
    selected_rows=[json.loads(l) for role in manifest['files'] for l in (P0/'splits'/f'{role}.jsonl').open(encoding='utf-8')]
    selected={r['id'] for r in selected_rows}
    selected_reviewers={r['reviewer'] for r in selected_rows if r.get('reviewer')}
    selected_asins={r['asin'] for r in selected_rows if r.get('asin')}
    population={}
    for kind in sorted({r['kind'] for r in ledger}):
        subset=[r for r in ledger if r['kind']==kind]
        population[kind]={'n':len(subset),'crowded':sum(r['crowded'] for r in subset),
            'protected_overlap':sum(r['protected_overlap'] for r in subset),'ambiguous':sum(r['ambiguous'] for r in subset)}
    rows=[];raw_product_counts=Counter()
    with gzip.open(P0/'reviews_Amazon_Instant_Video_5.json.gz','rt',encoding='utf-8') as f:
        for raw in map(json.loads,f):
            raw_product_counts[raw['asin']]+=1
            identity=json.dumps([raw.get('reviewerID'),raw.get('asin'),raw.get('unixReviewTime'),raw.get('reviewText')],ensure_ascii=False)
            rid='amazon/'+p.text_hash(identity)
            if rid not in by_id:continue
            info=by_id[rid]
            rows.append({'id':rid,'text':raw['reviewText'],'reviewer':raw['reviewerID'],'asin':raw['asin'],
                'root':info['group_id'],'crowded':info['crowded'],'protected_overlap':info['protected_overlap'],
                'ambiguous':info['ambiguous'],'words':words(raw['reviewText']),'full':p.canonical(raw['reviewText'])})
    assert len(rows)==36991
    for r in rows:r['manual_allowed']=r['id'] not in selected and r['reviewer'] not in selected_reviewers and r['asin'] not in selected_asins
    tokenizer=p._local_tokenizer(p.PACKAGE/'model/tokenizer')
    for start in range(0,len(rows),256):
        batch=rows[start:start+256]
        enc=tokenizer([r['text'] for r in batch],add_special_tokens=False,truncation=True,max_length=254,return_offsets_mapping=True)
        for r,offsets in zip(batch,enc['offset_mapping']):
            end=offsets[-1][1] if offsets else 0
            r['prefix']=p.canonical(r['text'][:end])
        if start%10000<256:print('local prefix audit',start,'/',len(rows),flush=True)
    views=[];buckets=defaultdict(list);unique={}
    for i,r in enumerate(rows):
        r['view_ids']=[];r['sketch_keys']=set()
        for kind,value in (('full',r['full']),('prefix',r['prefix'])):
            digest=p.text_hash(value)
            if digest in unique:
                j=unique[digest]
                r['view_ids'].append(j)
                r['sketch_keys'].update(views[j]['keys'])
                continue
            sh=p.shingles(value)
            j=len(views);keys=heapq.nsmallest(12,sh) if len(sh)>=16 else []
            unique[digest]=j
            views.append({'text':value,'owner':i,'kind':kind,'keys':keys,'n_shingles':len(sh)})
            r['view_ids'].append(j);r['sketch_keys'].update(keys)
            for k in keys:buckets[k].append(j)
    crowded={k:indices for k,indices in buckets.items() if len(indices)>512}
    print('local sketches complete',len(views),'views;',len(crowded),'confirmed-local crowded keys',flush=True)
    for r in rows:
        r['direct_local']=bool(r['sketch_keys'] & crowded.keys())
        if r['direct_local']:assert r['crowded']
    direct_roots={r['root'] for r in rows if r['direct_local']}
    direct_products={r['asin'] for r in rows if r['direct_local']}
    # Decode only the confirmed generic keys; do not retain every corpus trigram.
    phrases={}
    for v in views:
        pending=set(v['keys']) & crowded.keys() - phrases.keys()
        if not pending:continue
        ws=v['text'].split()
        for j in range(len(ws)-2):
            phrase=tuple(ws[j:j+3]);h=blake2b(('\0'.join(phrase)).encode(),digest_size=8).digest()
            if h in pending:
                phrases[h]=' '.join(phrase);pending.remove(h)
                if not pending:break
        if len(phrases)==len(crowded):break
    bucket_stats=[];pairs=[];manual_ids=set()
    by_row_id={r['id']:r for r in rows}
    for k,indices in sorted(crowded.items(),key=lambda item:(-len(item[1]),item[0])):
        owners={views[j]['owner'] for j in indices}
        owners_all={i for i,r in enumerate(rows) if k in r['sketch_keys']}
        unique_asins={rows[i]['asin'] for i in owners_all}
        bucket_roots={rows[i]['root'] for i in owners_all}
        root_members=[r for r in rows if r['root'] in bucket_roots]
        eligible_views=[j for j in indices if rows[views[j]['owner']]['manual_allowed'] and rows[views[j]['owner']]['crowded']]
        eligible_views.sort(key=lambda j:rank(rows[views[j]['owner']]['id']+'/'+views[j]['kind']))
        chosen=None
        # Same shared crowded key but unrelated texts is a counterexample to auto-exclusion.
        for aa in range(min(8,len(eligible_views)) if len(pairs)<8 else 0):
            j=eligible_views[aa];a=rows[views[j]['owner']]
            for kk in eligible_views[aa+1:aa+81]:
                b=rows[views[kk]['owner']]
                if a['asin']==b['asin'] or a['reviewer']==b['reviewer']:continue
                ash=p.shingles(views[j]['text']);bsh=p.shingles(views[kk]['text'])
                inter=len(ash&bsh);jac=inter/len(ash|bsh);cont=inter/min(len(ash),len(bsh))
                if jac<.1 and cont<.2:
                    chosen={'phrase':phrases.get(k),'left':a['id'],'right':b['id'],
                        'left_view':views[j]['kind'],'right_view':views[kk]['kind'],
                        'jaccard_shared_views':jac,'containment_shared_views':cont,
                        'threshold_match':p.similar(ash,bsh),'different_ASIN':True,'different_reviewer':True}
                    break
            if chosen:break
        if chosen:
            pairs.append(chosen);manual_ids.update((chosen['left'],chosen['right']))
        bucket_stats.append({'phrase':phrases.get(k),'key':k.hex(),'unique_views':len(indices),
            'distinct_owners':len(owners),'documents_with_key':len(owners_all),'ASINs_with_key':len(unique_asins),
            'root_member_documents':len(root_members),'full_views':sum(views[j]['kind']=='full' for j in indices),
            'prefix_views':sum(views[j]['kind']=='prefix' for j in indices),
            'all_pairs_if_expanded':len(indices)*(len(indices)-1)//2})
    for name,fn in [('length',lambda r:word_bin(r['words'])),('product_volume',lambda r:volume_bin(raw_product_counts[r['asin']]))]:
        groups=defaultdict(list)
        for r in rows:groups[fn(r)].append(r)
        population[name]={key:{'n':len(rs),'quarantined':sum(r['crowded'] for r in rs),
            'quarantine_rate':sum(r['crowded'] for r in rs)/len(rs),
            'confirmed_local_direct':sum(r['direct_local'] for r in rs)} for key,rs in sorted(groups.items())}
    # Independent known near-link evidence, not a certification of no other matches.
    known_links=p.read(P0/'integrity-packed/integrity.json')['links']
    near_roots={by_id[rid]['group_id'] for link in known_links for rid in (link['left'],link['right']) if rid in by_id}
    groups=defaultdict(list)
    for r in rows:
        if r['crowded'] and r['manual_allowed']:groups[word_bin(r['words'])].append(r)
    stratified=[]
    for label,rs in sorted(groups.items()):
        picked=sorted(rs,key=lambda r:rank(r['id']))[:4]
        stratified.extend(r['id'] for r in picked)
        manual_ids.update(r['id'] for r in picked)
    assert not manual_ids & selected
    assert not {by_row_id[r]['reviewer'] for r in manual_ids} & selected_reviewers
    assert not {by_row_id[r]['asin'] for r in manual_ids} & selected_asins
    # No final/calibration texts are emitted for human inspection.
    with (ROOT/'manual_cases.jsonl').open('x',encoding='utf-8') as f:
        for rid in sorted(manual_ids,key=rank):
            r=by_row_id[rid]
            f.write(json.dumps({**{k:r[k] for k in ('id','asin','reviewer','root','words','crowded','direct_local')},
                'stratified_case':rid in stratified,'review_excerpt':r['text'][:900],
                'purpose':'quarantined QA; exclude these identities/topics from future blind holdout if manually reviewed'},ensure_ascii=False)+'\n')
    p.dump(ROOT/'exposure_reserve.json',{'status':'QA selection; human review count to be confirmed separately',
        'record_ids':sorted(manual_ids),'ASINs':sorted({by_row_id[r]['asin'] for r in manual_ids}),
        'reviewerIDs':sorted({by_row_id[r]['reviewer'] for r in manual_ids}),
        'group_ids':sorted({by_row_id[r]['root'] for r in manual_ids}),
        'existing_splits_unchanged':True,'future_policy':'do not silently restore QA identities as blind holdout'})
    result={'status':'diagnostic_complete','scope':'Amazon-local lower-bound reconstruction, not full global reindex',
        'population':population,'local_unique_views':len(views),'local_crowded_keys':len(crowded),
        'buckets':bucket_stats,'witness_pairs':pairs,
        'amazon_direct_known_local':sum(r['direct_local'] for r in rows),
        'quarantined_with_known_local_trigger_in_root':sum(r['crowded'] and r['root'] in direct_roots for r in rows),
        'quarantined_without_own_known_local_trigger_but_root_has_one':sum(r['crowded'] and not r['direct_local'] and r['root'] in direct_roots for r in rows),
        'quarantined_without_recorded_near_link_in_root':sum(r['crowded'] and r['root'] not in near_roots for r in rows),
        'manual_cases_selected':len(manual_ids),'stratified_cases':len(stratified),
        'no_reconstructed_global_clean_claim':True,
        'frozen_threshold':package.threshold.value,'protected_inputs':before,'script_sha256':p.digest(Path(__file__))}
    for path,h in before.items():assert p.digest(path)==h,path
    after=p.load_gpu_package(p.PACKAGE)
    assert after.manifest['artifact_id']==package.manifest['artifact_id']
    p.dump(ROOT/'analysis.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('population','protected_inputs','buckets','witness_pairs')},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
