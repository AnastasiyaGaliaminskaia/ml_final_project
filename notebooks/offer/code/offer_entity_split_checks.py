"""Быстрые проверки схем разбиения и сохранённых агрегатов."""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
import pandas as pd
from offer_entity_split import splits, percentile, entity_prior, within


def synthetic():
    # Полный двудольный граф, повторяющиеся ID, оба класса в каждом блоке.
    raw=pd.DataFrame([(f'c{i}',f'j{j}',(i+j)%3==0) for i in range(12) for j in range(12)],columns=['candidate_id','job_id','y_offer'])
    raw['y_offer']=raw.y_offer.astype(int);raw['y_reach']=raw.y_offer
    for s in ('candidate','job','joint'):
        f=list(splits(raw,raw.index,s));assert len(f)==3
        test=np.concatenate([b for a,b in f]);assert len(test)==len(set(test))
        if s!='joint':assert set(test)==set(raw.index)
        else:assert len(test)<len(raw)
    f=list(splits(raw,raw.index,'joint',n=2,all_cross=True));assert set(np.concatenate([b for a,b in f]))==set(raw.index)
    assert np.allclose(percentile([0,1,1,2],[-1,0,1,2,3]),[0,.125,.5,.875,1])
    a,b=list(splits(raw,raw.index,'job'))[0];assert np.allclose(entity_prior(raw,a,b,'job_id'),raw.loc[a,'y_offer'].mean())
    assert np.isclose(within(raw,np.ones(len(raw)),'job_id')['auc'],.5)
    assert np.isclose(within(raw,raw.y_offer,'job_id')['auc'],1.)


def verify_results(path,data_dir=None):
    manifest=json.loads((path/'manifest.json').read_text(encoding='utf-8'));m=pd.read_csv(path/'metrics.csv');o=pd.read_csv(path/'overlap.csv');s=pd.read_csv(path/'summary.csv');d=pd.read_csv(path/'paired_deltas.csv')
    assert len(o)==9 and set(o.scheme)=={'candidate','job','joint'} and (o.groupby('scheme').size()==3).all()
    assert (o.loc[o.scheme.isin(['candidate','joint']),'candidate_overlap_ids']==0).all()
    assert (o.loc[o.scheme.isin(['job','joint']),'job_overlap_ids']==0).all()
    for scheme in ('candidate','job'):assert o.loc[o.scheme.eq(scheme),'test_n'].sum()==manifest['cohort_n']
    assert np.isclose(o.loc[o.scheme.eq('joint'),'test_n'].sum()/manifest['cohort_n'],manifest['joint_test_coverage'])
    paired=m[m.subset.eq('paired')].groupby(['fold','version','model'])
    assert (paired.size()==3).all() and (paired.n.nunique()==1).all() and (paired.offers.nunique()==1).all()
    job=m[m.scheme.isin(['job','joint']) & m.model.eq('Job prior smoothed')];assert np.allclose(job.roc_auc.dropna(),.5)
    assert not m.duplicated(['scheme','fold','subset','version','model']).any()
    assert (s.folds==3).all() and len(d)>0
    assert m[m.model.str.startswith('Hybrid')].brier.isna().all()
    if manifest['stage']:assert 'with_stage' in set(m.version)
    else:assert 'with_stage' not in set(m.version)
    if data_dir:
        for f,expected in manifest['input_sha256'].items():assert hashlib.sha256((data_dir/f).read_bytes()).hexdigest()==expected,f
    print('OK: разбиения, парные выборки, контрольные модели, агрегаты, контрольные суммы.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,required=True);p.add_argument('--data-dir',type=Path);args=p.parse_args();synthetic();verify_results(args.results,args.data_dir)
