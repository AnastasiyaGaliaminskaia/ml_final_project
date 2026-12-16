"""Проверки сохранённых результатов и схем разбиения (без обучения по умолчанию)."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from offer_quality import load_cohort, make_time_fold, make_group_folds, HORIZON, OUTER_YEARS

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent/'results'
TEAM_NOTEBOOKS = ROOT.parent.parent


def check_results():
    meta = json.loads((RESULTS/'manifest.json').read_text(encoding='utf-8'))
    for name,expected in meta['result_sha256'].items():
        path = RESULTS/name
        # CSV generated with LF; normalize CRLF on Windows Git checkouts.
        assert hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==expected, name
    m = pd.read_csv(RESULTS/'metrics.csv')
    assert not m.duplicated(['scheme','fold','model']).any()
    assert len(m)==35
    assert set(m[m.scheme.eq('group')].fold)=={1,2,3}
    assert set(m[m.scheme.eq('temporal')].fold)==set(OUTER_YEARS)
    assert (m.groupby(['scheme','fold']).size()==5).all()
    for _,g in m.groupby(['scheme','fold']):
        assert g.n.nunique()==g.offers.nunique()==g.train_n.nunique()==g.train_offers.nunique()==1
    assert m.ap.between(0,1).all() and m.roc_auc.between(0,1).all()
    inc = pd.read_csv(RESULTS/'stage_increment.csv')
    assert len(inc)==28 and not inc.duplicated(['scheme','fold','model']).any()
    assert set(inc[inc.scheme.eq('group')].fold)=={1,2,3}
    assert (inc.groupby(['scheme','fold']).size()==4).all()
    assert (inc.groupby(['scheme','fold']).train_n.nunique()==1).all()
    coh = pd.read_csv(RESULTS/'cohorts.csv')
    assert coh.n.sum()==meta['cohort_n']==30264 and coh.offers.sum()==meta['offers']==631
    assert coh.reach.sum()==2233 and coh.dated_interviews.sum()==1997
    assert m[m.scheme.eq('group')].groupby('model').n.sum().eq(coh.n.sum()).all()
    ab = pd.read_csv(RESULTS/'ablation_summary.csv').set_index('model')
    for name,g in m.groupby('model'):
        np.testing.assert_allclose(g[g.scheme.eq('group')].ap.mean(),ab.loc[name,'group_ap'],rtol=0,atol=1e-12)
        np.testing.assert_allclose(g[g.scheme.eq('temporal') & g.fold.le(2023)].ap.mean(),ab.loc[name,'temporal_ap'],rtol=0,atol=1e-12)
    for name,expected in meta['source_sha256'].items():
        source_dir = TEAM_NOTEBOOKS if name in ('dataset.py','compact_dataset.py') else ROOT
        actual = hashlib.sha256((source_dir/name).read_text(encoding='utf-8').encode()).hexdigest()
        if actual!=expected:
            print(f'ВНИМАНИЕ: {name} отличается от версии исследования; точное воспроизведение не подтверждено')
    print('OK: целостность агрегатов, полнота основных фолдов, сопоставимость выборок и метрик.')


def check_cohort(data_dir):
    raw,coh,exclusions = load_cohort(data_dir)
    expected=pd.read_csv(RESULTS/'cohorts.csv')
    pd.testing.assert_frame_equal(coh.reset_index(drop=True),expected,check_dtype=False,rtol=1e-10)
    assert len(raw)==30264 and raw.y_offer.sum()==631
    assert raw.index.is_unique and (raw.y_offer<=raw.y_reach).all()
    assert exclusions['offers_without_dated_interview']==236
    all_valid=[]
    for tr,va in make_group_folds(raw,raw.index):
        assert not set(tr)&set(va)
        assert not set(raw.loc[tr,'candidate_id'])&set(raw.loc[va,'candidate_id'])
        inner_valid=[]
        for a,b in make_group_folds(raw,tr,3,263):
            assert not set(raw.loc[a,'candidate_id'])&set(raw.loc[b,'candidate_id'])
            assert not set(raw.loc[a,'candidate_id'])&set(raw.loc[va,'candidate_id'])
            inner_valid.extend(b)
        assert len(inner_valid)==len(set(inner_valid))==len(tr) and set(inner_valid)==set(tr)
        all_valid.extend(va)
    assert len(all_valid)==len(set(all_valid))==len(raw) and set(all_valid)==set(raw.index)
    for year in range(2019,2025):
        tr,va=make_time_fold(raw,year)
        assert (raw.loc[tr,'split_date']+pd.Timedelta(days=HORIZON)).max()<raw.loc[va,'split_date'].min()
    print('OK: исходная когорта, зрелость меток, временная и вложенная групповая валидация.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path)
    args=p.parse_args()
    check_results()
    if args.data_dir is not None: check_cohort(args.data_dir)
