"""Verify audit witnesses and preserve data/package; never mutate existing splits."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
P0=ROOT.parent/'p0-splits-20261214'
sys.path.insert(0,str(P0))
import prepare as p


def main():
    assert not (ROOT/'verification.json').exists()
    a=p.read(ROOT/'analysis.json')
    assert p.digest(ROOT/'analyze.py')==a['script_sha256']
    for path,h in a['protected_inputs'].items():assert p.digest(path)==h,path
    package=p.load_gpu_package(p.PACKAGE)
    assert package.threshold.value==a['frozen_threshold']==.969521701335907
    cases=[json.loads(l) for l in (ROOT/'manual_cases.jsonl').open(encoding='utf-8')]
    ids={r['id'] for r in cases}
    assert len(cases)==len(ids)==28
    selected=[json.loads(l) for role in p.read(P0/'splits/manifest.json')['files'] for l in (P0/'splits'/f'{role}.jsonl').open(encoding='utf-8')]
    for field in ('id','reviewer','asin'):
        assert not {r[field] for r in cases} & {r[field] for r in selected if r.get(field)}
    source_cases={};phrase_df=Counter()
    ledger={r['id']:r for r in map(json.loads,(P0/'integrity-packed/group_ledger.jsonl').open(encoding='utf-8'))}
    phrases=[r['phrase'] for r in a['buckets']]
    with gzip.open(P0/'reviews_Amazon_Instant_Video_5.json.gz','rt',encoding='utf-8') as f:
        for raw in map(json.loads,f):
            identity=json.dumps([raw.get('reviewerID'),raw.get('asin'),raw.get('unixReviewTime'),raw.get('reviewText')],ensure_ascii=False)
            rid='amazon/'+p.text_hash(identity)
            if rid in ids:source_cases[rid]=raw
            if rid in ledger:
                canon=' '+p.canonical(raw['reviewText'])+' '
                for phrase in phrases:
                    if ' '+phrase+' ' in canon:phrase_df[phrase]+=1
    assert set(source_cases)==ids
    witnesses=[];positive_checks=0
    for pair in a['witness_pairs']:
        assert pair['left_view']==pair['right_view']=='full'
        x,y=source_cases[pair['left']],source_cases[pair['right']]
        assert x['asin']!=y['asin'] and x['reviewerID']!=y['reviewerID']
        sa=p.shingles(p.canonical(x['reviewText']));sb=p.shingles(p.canonical(y['reviewText']))
        j=len(sa&sb)/len(sa|sb);c=len(sa&sb)/min(len(sa),len(sb))
        assert abs(j-pair['jaccard_shared_views'])<1e-12
        assert abs(c-pair['containment_shared_views'])<1e-12
        assert not p.similar(sa,sb)
        witnesses.append({'phrase':pair['phrase'],'Jaccard':j,'containment':c,'matcher_accepts':False})
        for raw in (x,y):
            text=raw['reviewText'];canonical=p.canonical(text)
            assert p.canonical(text.swapcase())==canonical
            assert p.canonical(text.replace(' ','&#32;'))==canonical
            assert p.similar(p.shingles(canonical),p.shingles(canonical+' auditnonce'))
            positive_checks+=3
    tokenizer=p._local_tokenizer(p.PACKAGE/'model/tokenizer')
    short=[]
    for case in cases:
        if case['words']>=20:continue
        text=source_cases[case['id']]['reviewText']
        enc=tokenizer(text,add_special_tokens=False,truncation=True,max_length=254,return_offsets_mapping=True)
        end=enc['offset_mapping'][-1][1]
        nf=len(p.shingles(p.canonical(text)));npref=len(p.shingles(p.canonical(text[:end])))
        assert nf<16 and npref<16 and ledger[case['id']]['crowded']
        short.append({'id':case['id'],'words':case['words'],'full_distinct_shingles':nf,
                      'prefix_distinct_shingles':npref,'own_fingerprints':0,'quarantined':True})
    assert len(short)==4
    for path,h in a['protected_inputs'].items():assert p.digest(path)==h,path
    after=p.load_gpu_package(p.PACKAGE)
    assert after.manifest['artifact_id']==package.manifest['artifact_id']
    exposure=p.read(ROOT/'exposure_reserve.json')
    p.dump(ROOT/'manual_review.json',{'status':'28 QA excerpts reviewed; 20 stratified plus eight witness participants',
        'scope':'diagnostic, not representative; ordinary varied film/TV prose observed, no authorship authentication',
        'record_ids':exposure['record_ids'],'ASINs':exposure['ASINs'],'reviewerIDs':exposure['reviewerIDs'],
        'group_ids':exposure['group_ids'],'future_holdout_exclusion_required':True,
        'selected_split_record_reviewer_ASIN_overlap':0,
        'observations':['short varied reactions including all-caps, not long duplicate documents',
                        'long reviews include plot/acting criticism and packaging/service discussion',
                        'four witnesses sharing generic trigram have low mutual full-text similarity',
                        'four short examples have no eligible fingerprints but are quarantined through their group'],
        'short_zero_fingerprint_cases':short})
    p.dump(ROOT/'verification.json',{'status':'passed_audit_invariants',
        'witness_negative_pairs':len(witnesses),'identity_case_swap_HTML_near_positive_checks':positive_checks,
        'zero_own_fingerprint_quarantined_examples':len(short),
        'phrase_occurrence_DF_in_full_Amazon_documents':dict(phrase_df),
        'witnesses':witnesses,'qa_records':len(cases),
        'protected_data_splits_pointer_unchanged':True,'package_checkpoint_threshold_unchanged':True,
        'no_new_split':True,'no_detector_scoring':True,'no_training':True,'no_threshold_fitting':True,
        'analysis_sha256':p.digest(ROOT/'analysis.json'),'script_sha256':p.digest(Path(__file__))})
    print('PASS: 4 unrelated crowded witnesses, 24 normalization/near positives, 4 zero-sketch propagation cases; original splits/package unchanged')
    print(json.dumps(dict(phrase_df),ensure_ascii=False))


if __name__=='__main__':main()
