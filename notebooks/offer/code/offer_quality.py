"""Совершенствование модели оффера: фиксированный горизонт, OOF и регуляризация.

Исследовательская обучаемая конфигурация, не замена API v1. Адаптация идей
модели собеседования из dataset.py / compact_dataset.py (часть 1 проекта).
Сохранённые результаты относятся к ранее исследованным данным 2018–2024.
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from offer_dataset import load_jth, prepare_offer_targets, OFFER_COLUMNS
from offer_split import assemble_candidate_job_data
from offer_training import make_input, make_preprocessor, evaluate, skill_coverage_scores
# Общие модули части 1 остаются в notebooks/.
TEAM_NOTEBOOKS = Path(__file__).resolve().parents[2]
if str(TEAM_NOTEBOOKS) not in sys.path:
    sys.path.insert(0, str(TEAM_NOTEBOOKS))
from dataset import MATCH_PAIRS, PROFESSIONAL_CATEGORIES, _tokens, _safe_col_name
from compact_dataset import _range_to_number
SEED = 262
HORIZON = 90
YEARS = tuple(range(2018, 2025))
OUTER_YEARS = (2021, 2022, 2023, 2024)
RF_TREES = 500
THREADS = 4
CAND_NUM = ('llm_years_of_work_experience', 'llm_number_of_previous_positions', 'llm_number_of_unique_employers', 'llm_average_job_duration_months', 'llm_number_of_career_gaps')
CAND_CAT = ('llm_highest_diploma', 'llm_seniority_level', 'llm_management_experience', 'llm_leadership_experience')
JOB_NUM = ('llm_required_years_of_work_experience',)
JOB_CAT = ('llm_seniority_level',)
CAND_SKILLS = ('skills', 'llm_hard_skills', 'llm_soft_skills', 'llm_programming_languages', 'llm_tools_technologies')
JOB_SKILLS = ('skills', 'llm_hard_skills', 'llm_programming_languages', 'llm_tools_technologies')

from catboost import CatBoostClassifier
from scipy.special import expit
from scipy.optimize import brentq
import argparse

def load_cohort(data_dir):
    """Зрелые внутри календарного года когорты; ноль — отсутствие записи о событии."""
    c, j, h = load_jth(data_dir)
    t = prepare_offer_targets(h)
    start = t.split_date
    year = start.dt.year
    end = pd.to_datetime((year + 1).astype('Int64').astype(str) + '-01-01', format='%Y-%m-%d', errors='coerce')
    mature = year.isin(YEARS) & (start + pd.Timedelta(days=HORIZON)).lt(end)
    dates = h.set_index('application_id')
    offers = dates[list(OFFER_COLUMNS)].apply(pd.to_datetime, format='%Y-%m-%d', errors='coerce')
    ints = dates[['1st_interview_date', '2nd_interview_date', '3rd_interview_date', '4th_interview_date']].apply(pd.to_datetime, format='%Y-%m-%d', errors='coerce')
    raw = assemble_candidate_job_data(c, j, t.loc[mature]).set_index('application_id', drop=False)

    def within(events):
        lag = events.reindex(raw.index).sub(raw.split_date, axis=0).apply(lambda col: col.dt.days)
        return (((lag >= 0) & (lag <= HORIZON)).any(axis=1).astype(int), int((lag < 0).any(axis=1).sum()))
    yo, bad_o = within(offers)
    yi, bad_i = within(ints)
    raw['y_offer'] = yo
    raw['y_interview_date'] = yi
    raw['y_reach'] = np.maximum(yo, yi)
    raw['year'] = raw.split_date.dt.year.astype(int)
    raw['original_interview_archive'] = (dates.last_stage_reached.astype('string').str.contains('interview|offer', case=False, na=False) | ints.notna().any(axis=1)).reindex(raw.index).astype(int)
    for side in ('candidate', 'job'):
        d = pd.to_datetime(raw[f'{side}_create_date'], format='%Y-%m-%d', errors='coerce')
        future = d.gt(raw.split_date)
        raw[f'{side}_profile_after_start'] = future
        for col in [x for x in raw if x.startswith(side + '_') and x not in (side + '_id', side + '_create_date', side + '_profile_after_start')]:
            raw[col] = raw[col].mask(future)
    assert raw.index.is_unique and (raw.y_offer <= raw.y_reach).all()
    assert (raw.split_date + pd.Timedelta(days=90)).lt(pd.to_datetime((raw.year + 1).astype(str) + '-01-01')).all()
    summary = raw.groupby('year').agg(n=('y_offer', 'size'), offers=('y_offer', 'sum'), dated_interviews=('y_interview_date', 'sum'), reach=('y_reach', 'sum'), archive_interview=('original_interview_archive', 'sum'), candidates=('candidate_id', 'nunique'), jobs=('job_id', 'nunique'), candidate_future=('candidate_profile_after_start', 'sum'), job_future=('job_profile_after_start', 'sum')).reset_index()
    summary['offer_rate'] = summary.offers / summary.n
    exclusions = {'archive_n': len(h), 'missing_early_date': int(start.isna().sum()), 'year_outside_2018_2024': int(start.notna().sum() - year.isin(YEARS).sum()), 'immature_within_year': int(year.isin(YEARS).sum() - mature.sum()), 'included': len(raw), 'offer_before_start': bad_o, 'interview_before_start': bad_i, 'offers_without_dated_interview': int(((yo == 1) & (yi == 0)).sum())}
    return (raw, summary, exclusions)

def tokens(value):
    return frozenset((t for t in _tokens(value) if not t.startswith('_rare_')))

class InterviewInputs:
    """Адаптация compact_dataset.py: те же группы, train-словарь, train-медианы.
    Не создаёт глобальную матрицу multi-hot и не обращается к исходам.
    """

    def __init__(self, raw):
        self.numeric = pd.DataFrame(index=raw.index)
        self.cats = {}
        self.docs = {}
        cols = set([f'candidate_{c}' for c, _, _ in MATCH_PAIRS] + [f'job_{j}' for _, j, _ in MATCH_PAIRS] + [f'candidate_{c}' for c in CAND_SKILLS] + [f'job_{j}' for j in JOB_SKILLS] + ['job_expertise_area', 'job_llm_expertise_area'])
        for col in sorted(cols):
            self.docs[col] = raw[col].map(tokens)
        for side, nums, cats in [('candidate', CAND_NUM, CAND_CAT), ('job', JOB_NUM, JOB_CAT)]:
            for k in nums:
                self.numeric[f'{side}_{k}'] = pd.to_numeric(raw[f'{side}_{k}'].map(_range_to_number), errors='coerce')
            for k in cats:
                self.cats[f'{side}_{k}'] = raw[f'{side}_{k}'].astype('string').str.strip()
        js = [a if a else b for a, b in zip(self.docs['job_llm_expertise_area'], self.docs['job_expertise_area'])]
        for cat in PROFESSIONAL_CATEGORIES:
            self.numeric['job_category__' + _safe_col_name(cat)] = [int(cat in x) for x in js]
        self.numeric['job_category__known'] = [int(bool(x & set(PROFESSIONAL_CATEGORIES))) for x in js]
        totals = np.zeros(len(raw))
        required = np.zeros(len(raw))
        for c, j, label in MATCH_PAIRS:
            left = self.docs['candidate_' + c]
            right = self.docs['job_' + j]
            count = np.array([len(a & b) for a, b in zip(left, right)], dtype=float)
            n = np.array([len(b) for b in right], dtype=float)
            known = np.array([bool(a) and bool(b) for a, b in zip(left, right)])
            self.numeric[f'match_{label}_count'] = np.where(known, count, np.nan)
            self.numeric[f'match_{label}_ratio'] = np.divide(count, n, out=np.full(len(n), np.nan), where=known)
            self.numeric[f'match_{label}_has_requirements'] = (n > 0).astype(float)
            totals += np.where(known, count, 0)
            required += np.where(known, n, 0)
        self.numeric['match_total_count'] = np.where(required > 0, totals, np.nan)
        self.numeric['match_ratio'] = np.divide(totals, required, out=np.full(len(raw), np.nan), where=required > 0)
        self.numeric['match_has_requirements'] = (required > 0).astype(float)
        self.doc_fields = tuple(('candidate_' + f for f in CAND_SKILLS)) + tuple(('job_' + f for f in JOB_SKILLS))
        forbidden = ('target', 'offer', 'interview', 'salary', 'nationality', 'sex', 'age_bucket', 'zipcode')
        assert not any((any((s in k for s in forbidden)) for k in [*self.numeric, *self.cats, *self.doc_fields]))

    def fold(self, train, valid):
        assert not set(train) & set(valid)
        budget = 296 - len(self.numeric.columns) - len(self.cats)
        vocabulary = []
        for side, limit in [('candidate', budget // 2), ('job', budget - budget // 2)]:
            counts = Counter()
            for col in self.doc_fields:
                if col.startswith(side + '_'):
                    for row in self.docs[col].loc[train]:
                        counts.update(((col, t) for t in row))
            vocabulary.extend((k for k, v in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:limit]))
        maps = {k: {v: i for i, v in enumerate(sorted(set(s.loc[train].dropna())))} for k, s in self.cats.items()}

        def matrix(ix):
            nums = self.numeric.loc[ix].to_numpy(dtype=float)
            cat = np.column_stack([self.cats[k].loc[ix].map(m).to_numpy(dtype=float, na_value=np.nan) for k, m in maps.items()])
            docs = {k: self.docs[k].loc[ix].tolist() for k in self.doc_fields}
            bits = np.column_stack([[t in a for a in docs[k]] for k, t in vocabulary])
            return np.column_stack((nums, cat, bits)).astype(np.float32)
        a, b = (matrix(train), matrix(valid))
        imp = SimpleImputer(strategy='median', keep_empty_features=True)
        a = imp.fit_transform(a)
        b = imp.transform(b)
        varying = np.ptp(a, axis=0) > 0
        assert np.isfinite(a).all() and np.isfinite(b).all()
        return (a[:, varying], b[:, varying])

def logscore(p):
    return logit(np.clip(np.asarray(p, dtype=float), 1e-05, 1 - 1e-05)).reshape(-1, 1)

def make_group_folds(raw, index, n=3, seed=SEED):
    part = raw.loc[index]
    split = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    for a, b in split.split(part, part.y_offer, part.candidate_id):
        tr, va = (part.index[a], part.index[b])
        assert not set(raw.loc[tr, 'candidate_id']) & set(raw.loc[va, 'candidate_id'])
        yield (tr, va)

def make_time_fold(raw, year):
    tr = raw.index[raw.year.lt(year)]
    va = raw.index[raw.year.eq(year)]
    assert (raw.loc[tr, 'split_date'] + pd.Timedelta(days=90)).max() < raw.loc[va, 'split_date'].min()
    return (tr, va)

def stage(inputs,raw,tr,va,trees=RF_TREES):
    """Прогноз датированного интервью или оффера, а не наблюдаемый исход."""
    a,b=inputs.fold(tr,va)
    model=RandomForestClassifier(n_estimators=trees,max_depth=None,max_features='sqrt',min_samples_split=5,min_samples_leaf=5,class_weight='balanced_subsample',random_state=42,n_jobs=THREADS)
    model.fit(a,raw.loc[tr,'y_reach']); return pd.Series(model.predict_proba(b)[:,1],index=va)

def calibration(p,y,kind):
    z=logit(np.clip(p,1e-6,1-1e-6)); y=np.asarray(y)
    if kind=='intercept':
        shift=brentq(lambda b:expit(z+b).mean()-y.mean(),-30,30); return lambda s:expit(logit(np.clip(s,1e-6,1-1e-6))+shift),shift,1.
    m=LogisticRegression(C=1.,max_iter=1000).fit(z.reshape(-1,1),y)
    return lambda s:m.predict_proba(logit(np.clip(s,1e-6,1-1e-6)).reshape(-1,1))[:,1],float(m.intercept_[0]),float(m.coef_[0,0])

# Конфигурации зафиксированы после исследовательского сравнения.
# CB base — контроль для оценки эффекта L2, не новая рекомендуемая модель.
CONFIGS = {"CB base": 10, "CB L2 40": 40, "LR base": None}


def fit_offer_candidates(raw, x, ix, va, oof, sp, configs=CONFIGS):
    """Обучает модели на одних и тех же строках и преобразованиях.

    oof: прогнозы этапа для train, полученные без обучения на этих строках;
    sp: прогнозы этапа для внешнего фолда. История их формирования — ответственность
    вызывающего кода (см. run_quality). Возвращает агрегируемые прогнозы, модели
    и обученные преобразования. Наблюдаемые исходы этапа в X не включаются.
    """
    if not len(ix) or set(ix) & set(va):
        raise ValueError('Непустые непересекающиеся train/validation обязательны')
    if not oof.loc[ix].notna().all() or not sp.loc[va].notna().all():
        raise ValueError('Отсутствуют вневыборочные прогнозы этапа')
    prep = make_preprocessor('enriched')
    a, b = prep.fit_transform(x.loc[ix]), prep.transform(x.loc[va])
    sc = StandardScaler().fit(logscore(oof.loc[ix]))
    A = np.column_stack([a, sc.transform(logscore(oof.loc[ix]))])
    B = np.column_stack([b, sc.transform(logscore(sp.loc[va]))])
    y = raw.loc[ix, 'y_offer'].to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError('Для обучения нужны оба класса')
    models, pred, info = {}, {}, {}
    for name, l2 in configs.items():
        if l2 is None:
            model = LogisticRegression(C=.03,max_iter=1500,solver='lbfgs',random_state=SEED)
        else:
            model = CatBoostClassifier(iterations=300,depth=4,learning_rate=.04,
                l2_leaf_reg=l2,loss_function='Logloss',verbose=False,
                random_seed=SEED,thread_count=THREADS,allow_writing_files=False)
        model.fit(A,y)
        models[name] = model
        pred[name] = model.predict_proba(B)[:,1]
        info[name] = dict(train_n=len(y),train_offers=int(y.sum()),
                          train_ap=average_precision_score(y,model.predict_proba(A)[:,1]),
                          features=A.shape[1])
    pred['Dummy'] = np.full(len(va),y.mean())
    pred['Skill rule'] = skill_coverage_scores(x.loc[va])
    info['Dummy'] = info['Skill rule'] = dict(train_n=len(y),train_offers=int(y.sum()),train_ap=np.nan,features=0)
    f = raw.loc[va,['candidate_id','year','y_offer']].copy()
    for k,v in pred.items(): f[k] = v
    return f, info, models, prep, sc


def record(f,info,scheme,fold):
    rows = []
    for name,i in info.items():
        m = evaluate(f.y_offer,f[name],probabilistic=name!='Skill rule')
        rows.append(dict(scheme=scheme,fold=fold,model=name,**i,**m,
                         mean_prediction=float(f[name].mean()) if name!='Skill rule' else np.nan))
    return rows


def cal_record(f,calf,scheme,fold):
    # В сохранённом исследовании калибровались базовые CB и LR, не CB L2=40.
    rows = []
    for name in ['CB base','LR base']:
        for kind in ['raw','intercept','sigmoid']:
            if kind=='raw': p,shift,slope = f[name],0.,1.
            else:
                fn,shift,slope = calibration(calf[name].to_numpy(),calf.y_offer,kind)
                p = fn(f[name].to_numpy())
            rows.append(dict(scheme=scheme,fold=fold,model=name,calibration=kind,
                cal_n=len(calf),cal_offers=int(calf.y_offer.sum()),shift=shift,slope=slope,
                mean_prediction=np.mean(p),**evaluate(f.y_offer,p)))
    return rows


def run_quality(data_dir, output, trees=RF_TREES, scheme='all', through_year=2024,
                group_calibration=False):
    """Повтор выбранных сравнений. Результаты не заменяют артефакты API v1.

    При temporal обучение только на предыдущих годах с созревшими метками.
    При group внутренний cross-fitting исключает кандидатов внешнего фолда.
    Данные 2024 уже раскрыты; group смешивает годы, независимого теста нет.
    """
    raw, cohorts, exclusions = load_cohort(data_dir)
    x = make_input(raw,'enriched'); inputs = InterviewInputs(raw)
    out = Path(output); out.mkdir(parents=True,exist_ok=True)
    cohorts.to_csv(out/'cohorts.csv',index=False)
    pd.DataFrame([exclusions]).to_csv(out/'exclusions.csv',index=False)
    rows, cal, stage_rows = [], [], []
    def save():
        pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
        pd.DataFrame(cal).to_csv(out/'calibration.csv',index=False)
        pd.DataFrame(stage_rows).to_csv(out/'stage.csv',index=False)
    def record_stage(sp,va,scheme,fold):
        stage_rows.append(dict(scheme=scheme,fold=fold,**evaluate(raw.loc[va,'y_reach'],sp.loc[va])))
    if scheme in ('all','temporal'):
        past = pd.Series(np.nan,index=raw.index); previous = None
        for year in range(2019,through_year+1):
            tr,va = make_time_fold(raw,year); sp = stage(inputs,raw,tr,va,trees)
            if year>=2021:
                ix = past.dropna().index.intersection(tr,sort=False)
                f,info,*_ = fit_offer_candidates(raw,x,ix,va,past,sp)
                rows += record(f,info,'temporal',year)
                record_stage(sp,va,'temporal',year)
                if previous is not None: cal += cal_record(f,previous,'temporal',year)
                previous = f; save()
                print(f'temporal {year} done',flush=True)
            past.loc[va] = sp
    if scheme in ('all','group'):
        for fold,(tr,va) in enumerate(make_group_folds(raw,raw.index),1):
            oof = pd.Series(np.nan,index=tr)
            inn = list(make_group_folds(raw,tr,3,SEED+1))
            for a,b in inn: oof.loc[b] = stage(inputs,raw,a,b,trees)
            sp = stage(inputs,raw,tr,va,trees)
            f,info,*_ = fit_offer_candidates(raw,x,tr,va,oof,sp)
            rows += record(f,info,'group',fold); record_stage(sp,va,'group',fold)
            save(); print(f'group {fold} done',flush=True)
            if group_calibration:
                a,cv = inn[0]; b,c = inn[1][1],inn[2][1]
                assert set(b)|set(c)==set(a)
                assert not set(raw.loc[a,'candidate_id']) & set(raw.loc[cv,'candidate_id'])
                o2 = pd.concat([stage(inputs,raw,b,c,trees),stage(inputs,raw,c,b,trees)])
                both = cv.append(va); stage_both = stage(inputs,raw,a,both,trees)
                cf,*_ = fit_offer_candidates(raw,x,a,both,o2,stage_both,
                                               {k:CONFIGS[k] for k in ('CB base','LR base')})
                cal += cal_record(cf.loc[va],cf.loc[cv],'group_holdout',fold); save()
    return pd.DataFrame(rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--trees',type=int,default=RF_TREES)
    p.add_argument('--scheme',choices=['all','temporal','group'],default='all')
    p.add_argument('--through-year',type=int,choices=OUTER_YEARS,default=2024)
    p.add_argument('--group-calibration',action='store_true')
    args = p.parse_args()
    if args.trees < 1: p.error('--trees must be positive')
    with threadpool_limits(limits=THREADS):
        run_quality(args.data_dir,args.output,args.trees,args.scheme,args.through_year,args.group_calibration)
