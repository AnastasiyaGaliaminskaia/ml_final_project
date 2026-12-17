"""Быстрые проверки абляций: признаки, фолды, сравнимость и агрегаты."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
from offer_enrichment import salary_features, token_document, SkillDocuments, VARIANTS, FIELDS, MODELS


def synthetic():
    sample=pd.DataFrame({'job_salary':[50000.,None,999999.,0.],
        'job_llm_salary_estimation_eur_per_year':[60000.,55000.,0.,70000.],
        'candidate_llm_estimated_salary_eur_per_year':[40000.,0.,50000.,10000.],
        'job_daily_rate':[500.,None,0.,-1.]})
    x=salary_features(sample)
    assert x.job_salary_given.tolist()==[1.,0.,0.,0.]
    assert x.job_salary_fallback.tolist()==[0.,1.,0.,1.]
    assert np.isclose(x.job_filled_log.iloc[0],np.log(50000))
    assert np.isclose(x.job_filled_log.iloc[1],np.log(55000))
    assert np.isnan(x.job_filled_log.iloc[2]) and np.isnan(x.salary_ratio_log.iloc[1])
    assert np.isclose(x.salary_ratio_log.iloc[0],np.log(50000/40000))
    assert token_document(['Python; python; _rare_skill_; none; SQL',None])==('python','sql')
    assert token_document([None,np.nan,''])==()
    # Словарь и SVD не должны зависеть от документов внешнего фолда.
    raw=pd.DataFrame({'candidate_id':[f'c{i}' for i in range(12)],'job_id':[f'j{i}' for i in range(12)]})
    for side in ('candidate','job'):
        for f in FIELDS:raw[side+'_'+f]=['python;sql;java']*6+['excel;sql;java']*4+['test_only']*2
    tr=raw.index[:10];te=raw.index[10:]
    a,b,meta=SkillDocuments(raw).fold(tr,te)
    assert b.embedding_known.eq(0).all() and b.cosine.isna().all()
    raw.loc[te,'job_skills']='new_test_token;python'
    a2,b2,meta2=SkillDocuments(raw).fold(tr,te)
    pd.testing.assert_frame_equal(a,a2);assert meta==meta2
    assert not any('actual_salary' in c for fields in VARIANTS.values() for c in fields)


def verify_results(path,data_dir=None,reference=None):
    manifest=json.loads((path/'manifest.json').read_text(encoding='utf-8'))
    m=pd.read_csv(path/'metrics.csv');s=pd.read_csv(path/'summary.csv');o=pd.read_csv(path/'overlap.csv');e=pd.read_csv(path/'embedding_coverage.csv');d=pd.read_csv(path/'deltas.csv');cov=pd.read_csv(path/'salary_coverage.csv')
    expected={'candidate':3,'job':3,'joint':3,'temporal':4}
    requested=manifest['scheme'];expected={k:v for k,v in expected.items() if requested=='all' or k==requested or (requested=='group' and k!='temporal')}
    assert o.groupby('scheme').size().to_dict()==expected
    assert len(o)==len(e) and not o.duplicated(['scheme','fold']).any()
    assert (o.loc[o.scheme.isin(['candidate','joint']),'candidate_overlap_ids']==0).all()
    assert (o.loc[o.scheme.isin(['job','joint']),'job_overlap_ids']==0).all()
    assert (e.test_known<=e.test_n).all() and (e.train_known<=e.train_n).all()
    assert (e.dimensions<=32).all() and (e.vocab>0).all()
    assert cov.n.sum()==manifest['cohort_n'] and cov.offers.sum()==manifest['cohort_offers']
    assert (cov.valid_salary<=cov.raw_salary).all() and (cov.valid_salary+cov.fallback<=cov.n).all()
    keys=['scheme','fold','subset','variant','model']; assert not m.duplicated(keys).any()
    assert set(m.variant)==set(manifest['variants'])
    assert (m.groupby(['scheme','fold','subset']).n.nunique()==1).all()
    assert (m.groupby(['scheme','fold','subset']).offers.nunique()==1).all()
    for v in manifest['variants']:
        part=m[m.variant.eq(v)&m.model.isin(MODELS)]
        assert (part.groupby(['scheme','fold','subset']).size()==3).all()
        assert len(part)==len(m[m.variant.eq('base')&m.model.isin(MODELS)])
    assert m[m.model.str.startswith('Hybrid')].brier.isna().all()
    assert np.allclose(m.loc[m.model.eq('Dummy'),'roc_auc'].dropna(),.5)
    paired=m[m.subset.eq('paired')].groupby(['fold','variant','model'])
    assert (paired.n.nunique()==1).all() and (paired.offers.nunique()==1).all()
    cols=['ap','roc_auc','precision_at_10pct','recall_at_10pct','brier','logloss','candidate_auc','candidate_hit1','candidate_random_hit1','job_auc']
    group=['scheme','subset','variant','model']
    rebuilt=m.groupby(group)[cols].mean().sort_index();saved=s.set_index(group)[cols].sort_index()
    pd.testing.assert_frame_equal(rebuilt,saved,check_exact=False,atol=1e-10)
    base=m[m.variant.eq('base')][['scheme','fold','subset','model',*cols]]
    j=m.merge(base,on=['scheme','fold','subset','model'],suffixes=('','_base'),validate='many_to_one')
    for c in cols: j[c+'_delta']=j[c]-j[c+'_base']
    dd=[c+'_delta' for c in cols]
    pd.testing.assert_frame_equal(j.set_index(keys)[dd].sort_index(),d.set_index(keys)[dd].sort_index(),check_exact=False,atol=1e-10)
    if data_dir:
        for f,expected_hash in manifest['input_sha256'].items():assert hashlib.sha256((data_dir/f).read_bytes()).hexdigest()==expected_hash,f
    if reference:
        old=pd.read_csv(reference/'metrics.csv');version='with_stage' if manifest['stage'] else 'without_stage'
        old=old[old.version.eq(version)];a=m[m.variant.eq('base')&m.model.isin(MODELS)&m.scheme.ne('temporal')]
        b=a.merge(old,on=['scheme','fold','subset','model'],suffixes=('','_old'),validate='one_to_one')
        assert len(a)==len(b)
        for c in ['n','offers','train_n','train_offers']:assert b[c].eq(b[c+'_old']).all()
        # Между версиями библиотек возможны изменения оценок; проверяем сопоставимость
        # составов фолдов и выводим численное отклонение, а не скрываем его.
        if len(b):print('Максимальное отклонение AP от контроля коммита 10:',round(float((b.ap-b.ap_old).abs().max()),8))
    print('OK: зарплатные признаки, LSA, разбиения, контрольные модели, агрегаты, дельты, контрольные суммы.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,required=True);p.add_argument('--data-dir',type=Path);p.add_argument('--reference',type=Path);a=p.parse_args();synthetic();verify_results(a.results,a.data_dir,a.reference)
