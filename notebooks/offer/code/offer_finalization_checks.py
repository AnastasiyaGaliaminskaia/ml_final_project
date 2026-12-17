"""Проверки сохранённых метрик, экспортированных артефактов и контракта; без переобучения."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from offer_finalization import CONFIGS, weighted_ranker, sha


def run(results, data_dir, reference, model_dir):
    p=Path(results);manifest=json.loads((p/'manifest.json').read_text(encoding='utf-8'));meta=json.loads((Path(model_dir)/'offer_model_metadata.json').read_text(encoding='utf-8'))
    assert manifest['selected']=='CB base' and manifest['outer_folds']==13 and manifest['cohort_n']==30264 and manifest['offers']==631
    assert meta['target']=='recorded_offer_within_90_days' and meta['horizon_days']==90 and meta['probability_validated'] is False
    assert not meta['stage_used'] and not meta['salary_used'] and not meta['lsa_used']
    assert meta['train_n']==meta['calibration_n']==manifest['cohort_n'] and meta['train_offers']==meta['calibration_offers']==manifest['offers']
    assert manifest['export_rows_checked']==30264 and manifest['export_max_abs_error']<1e-10
    for k,h in manifest['data_sha256'].items():assert sha(Path(data_dir)/k)==h
    assert meta['data_sha256']==manifest['data_sha256'] and meta['sha256']==manifest['artifact_sha256']
    for k,h in meta['sha256'].items():assert sha(Path(model_dir)/k)==h
    m=pd.read_csv(p/'metrics.csv');s=pd.read_csv(p/'summary.csv');c=pd.read_csv(p/'calibration_metrics.csv');cs=pd.read_csv(p/'calibration_summary.csv');params=pd.read_csv(p/'calibration_parameters.csv');bins=pd.read_csv(p/'calibration_bins.csv')
    assert len(params)==13 and params[['scheme','fold']].drop_duplicates().shape[0]==13 and params.slope.gt(0).all()
    keys=['scheme','fold','subset'];assert not m.duplicated(keys+['model']).any() and not c.duplicated(keys+['model']).any()
    assert set(m.model)=={'Dummy','Hybrid LR',*CONFIGS}
    for _,g in m.groupby(keys):
        assert len(g)==6 and g[['n','offers','train_n','train_offers']].nunique().eq(1).all()
        assert np.isclose(g.loc[g.model=='Dummy','ap'].iloc[0],g.rate.iloc[0])
    assert m[m.scheme.eq('joint')&m.subset.eq('paired')&m.model.eq('CB base')].n.sum()==9934
    assert m[m.scheme.eq('joint')&m.subset.eq('paired')&m.model.eq('CB base')].offers.sum()==214
    ref=pd.read_csv(Path(reference)/'metrics.csv');ref=ref[ref.version.eq('without_stage')]
    for old,new in [('CatBoost L2=40','CB base'),('LogReg C=.03','LR base'),('Hybrid LR + 75% skills','Hybrid LR')]:
        a=m[m.model.eq(new)&m.scheme.ne('temporal')];b=ref[ref.model.eq(old)];q=a.merge(b,on=keys,suffixes=('','_ref'),validate='one_to_one');assert len(q)==len(a)
        for k in ['n','offers','ap','roc_auc','candidate_auc','candidate_hit1']:np.testing.assert_allclose(q[k],q[k+'_ref'],atol=1e-9,equal_nan=True)
    for table,summary in [(m,s),(c,cs)]:
        cols=['ap','roc_auc','brier','logloss','candidate_auc','candidate_hit1','mean_score','rate']
        q=table.groupby(['scheme','subset','model'])[cols].mean().reset_index().merge(summary,on=['scheme','subset','model'],suffixes=('','_ref'),validate='one_to_one');assert len(q)==len(summary)
        for k in cols:np.testing.assert_allclose(q[k],q[k+'_ref'],atol=1e-10,equal_nan=True)
    q=c[c.model.eq('raw')].merge(c[c.model.eq('sigmoid')],on=keys,suffixes=('','_cal'),validate='one_to_one');assert len(q)==len(c)//3
    for k in ['ap','roc_auc','candidate_auc','candidate_hit1']:np.testing.assert_allclose(q[k],q[k+'_cal'],atol=1e-10,equal_nan=True)
    q=bins.groupby(keys+['method'])[['n','offers']].sum().reset_index().merge(c,left_on=keys+['method'],right_on=keys+['model'],suffixes=('','_metric'),validate='one_to_one');assert len(q)==len(c)
    for k in ['n','offers']:np.testing.assert_array_equal(q[k],q[k+'_metric'])
    for name in ['bootstrap.csv','bootstrap_salary.csv']:
        t=pd.read_csv(p/name);assert len(t)==24 and t.repeats.eq(300).all() and t.low.le(t.high).all()
        for _,r in t.iterrows():
            v=m[m.scheme.eq(r.scheme)&m.subset.eq(r.subset)]
            if r.period=='2024':v=v[v.fold.eq(2024)]
            if r.period=='2021-2023':v=v[v.fold.le(2023)]
            delta=v[v.model.eq(r.model)][r.metric].mean()-v[v.model.eq(r.reference)][r.metric].mean();assert np.isclose(delta,r.delta,atol=1e-10)
    # Независимая сверка формулы взвешенной AP/AUC при равенствах и нулевых весах.
    rng=np.random.default_rng(42)
    for _ in range(20):
        y=rng.integers(0,2,100);scores=rng.integers(0,8,100);weights=rng.integers(0,3,100)
        np.testing.assert_allclose(weighted_ranker(y,scores)(weights),[average_precision_score(y,scores,sample_weight=weights),roc_auc_score(y,scores,sample_weight=weights)],atol=1e-12)
    imp=pd.read_csv(p/'importance.csv');assert len(imp)==meta['encoded_features'] and imp.importance.ge(0).all() and np.isclose(imp.importance.sum(),100)
    root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root))
    from prediction.offer_pred import ResearchOfferPredictor
    ResearchOfferPredictor(model_dir)
    print('OK: 13 фолдов, сопоставимость с коммитом 10, калибровка, парные интервалы, важность и артефакты.')

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--results',type=Path,required=True);a.add_argument('--data-dir',type=Path,required=True);a.add_argument('--reference',type=Path,required=True);a.add_argument('--model-dir',type=Path,default=Path('prediction'));p=a.parse_args();run(p.results,p.data_dir,p.reference,p.model_dir)
