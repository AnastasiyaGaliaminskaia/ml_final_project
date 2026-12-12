"""Модель наличия зафиксированного оффера: единый интерфейс экспериментов.

Признаки рассчитываются из сырых профилей. Обучаемые преобразования входят
в Pipeline; идентификаторы и даты этапов используются только для оценки.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Mapping
import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GroupKFold
from catboost import CatBoostClassifier
from offer_features import build_offer_features, get_feature_columns, make_offer_preprocessor

SEED = 262
THREADS = 3
FEATURE_SETS = ('basic', 'extended', 'compact', 'enriched', 'tokens')
# Компактный набор исключает группы с резким сдвигом заполненности.
COMPACT_DROP = ('experience', 'job_category', 'main_category')
EXTRA_NUM = ('llm_candidate_experience_min', 'llm_job_experience_required',
             'llm_experience_shortfall', 'llm_experience_both_known',
             'llm_expertise_overlap', 'llm_expertise_coverage', 'llm_expertise_both_known',
             'llm_category_overlap', 'llm_category_coverage', 'llm_category_both_known')
TOKEN_COLS = ('candidate_skill_tokens', 'job_skill_tokens', 'shared_skill_tokens',
              'candidate_hard_skill_tokens', 'job_hard_skill_tokens', 'shared_hard_skill_tokens')


def skill_terms(value):
    if pd.isna(value):
        return []
    return sorted({x.strip().casefold() for x in str(value).split(';')
                   if x.strip() and not x.strip().startswith('_rare')})


def token_document(value):
    return ';'.join(skill_terms(value)) or '__no_known_skill__'


def shared_document(left, right):
    return ';'.join(sorted(set(skill_terms(left)) & set(skill_terms(right)))) or '__no_shared_skill__'


def feature_columns(feature_set):
    if feature_set not in FEATURE_SETS:
        raise ValueError(f'Неизвестный набор: {feature_set}')
    num, cat = get_feature_columns('basic' if feature_set in ('basic', 'compact') else 'extended')
    if feature_set == 'compact':
        num = tuple(c for c in num if not any(t in c for t in COMPACT_DROP))
        cat = tuple(c for c in cat if not any(t in c for t in COMPACT_DROP))
    if feature_set in ('enriched', 'tokens'):
        num = (*num, *EXTRA_NUM)
    return tuple(num), tuple(cat), TOKEN_COLS if feature_set == 'tokens' else ()


def make_input(raw, feature_set='basic'):
    """Детерминированное преобразование профилей без обращения к таргету."""
    num, cat, text = feature_columns(feature_set)
    out = build_offer_features(raw, feature_set='basic' if feature_set in ('basic', 'compact') else 'extended')
    if feature_set in ('enriched', 'tokens'):
        def min_years(x):
            if pd.isna(x):
                return np.nan
            match = re.fullmatch(r'(?:>=\s*)?(\d+)(?:\s*[-–]\s*\d+)?', str(x).strip())
            return float(match.group(1)) if match else np.nan
        a = raw['candidate_llm_years_of_work_experience'].map(min_years)
        b = pd.to_numeric(raw['job_llm_required_years_of_work_experience'], errors='coerce')
        known = a.notna() & b.notna()
        out['llm_candidate_experience_min'] = a
        out['llm_job_experience_required'] = b
        out['llm_experience_shortfall'] = (b-a).clip(lower=0).where(known)
        out['llm_experience_both_known'] = known.astype('int8')
        for prefix, f in [('llm_expertise','llm_expertise_area'), ('llm_category','llm_job_category')]:
            left = [set(skill_terms(v)) for v in raw[f'candidate_{f}']]
            right = [set(skill_terms(v)) for v in raw[f'job_{f}']]
            out[prefix+'_overlap'] = [float(bool(a & b)) if a and b else np.nan for a,b in zip(left,right)]
            out[prefix+'_coverage'] = [len(a & b)/len(b) if a and b else np.nan for a,b in zip(left,right)]
            out[prefix+'_both_known'] = [int(bool(a and b)) for a,b in zip(left,right)]
    if text:
        for prefix, source in [('skill','skills'), ('hard_skill','llm_hard_skills')]:
            left, right = raw['candidate_'+source], raw['job_'+source]
            out[f'candidate_{prefix}_tokens'] = left.map(token_document)
            out[f'job_{prefix}_tokens'] = right.map(token_document)
            out[f'shared_{prefix}_tokens'] = [shared_document(a,b) for a,b in zip(left,right)]
    result = out.loc[:, list((*num,*cat,*text))]
    assert result.index.equals(raw.index)
    assert not any(c.endswith(('_id','_date')) or 'target' in c or 'interview' in c or 'offer' in c for c in result.columns)
    return result


def make_preprocessor(feature_set):
    if feature_set in ('basic','extended'):
        return make_offer_preprocessor(feature_set=feature_set)
    num,cat,txt = feature_columns(feature_set)
    blocks = [
        ('num', Pipeline([('impute',SimpleImputer(strategy='constant',fill_value=0.,keep_empty_features=True)),
                          ('scale',StandardScaler())]), list(num)),
        ('cat', Pipeline([('impute',SimpleImputer(strategy='constant',fill_value='__missing__',keep_empty_features=True)),
                          ('onehot',OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=50,
                                                  sparse_output=False,dtype=np.float32))]), list(cat)),
    ]
    for i,c in enumerate(txt):
        blocks.append((f'tokens{i}', CountVectorizer(tokenizer=skill_terms, token_pattern=None, lowercase=False,
                       binary=True, min_df=30, max_features=60, dtype=np.float32), c))
    return Pipeline([('encode',ColumnTransformer(blocks,remainder='drop',sparse_threshold=0)),
                     ('drop_train_constant',VarianceThreshold(0.))])


class CatBoostAdapter(ClassifierMixin, BaseEstimator):
    """Совместимый с sklearn Pipeline адаптер CatBoost (включая sklearn >=1.6)."""
    def __init__(self, params=None):
        self.params = params

    def fit(self, X, y):
        self.estimator_ = CatBoostClassifier(**(self.params or {}))
        self.estimator_.fit(X, y)
        self.classes_ = np.asarray(self.estimator_.classes_)
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)

    def get_feature_importance(self, *args, **kwargs):
        return self.estimator_.get_feature_importance(*args, **kwargs)


def make_model(model_type, feature_set='basic', params: Mapping | None=None):
    """Общий конструктор; гиперпараметры передаются через params."""
    p = dict(params or {})
    if model_type == 'dummy':
        return DummyClassifier(**{'strategy':'prior', **p})
    if model_type == 'logistic':
        est = LogisticRegression(**{'C':0.1, 'max_iter':1500, 'solver':'lbfgs', 'random_state':SEED, **p})
    elif model_type == 'forest':
        est = RandomForestClassifier(**{'n_estimators':160,'max_depth':5,'min_samples_leaf':25,
                                        'max_features':0.7,'n_jobs':THREADS,'random_state':SEED, **p})
    elif model_type == 'catboost':
        est = CatBoostAdapter(params={'iterations':300,'depth':4,'learning_rate':0.04,'l2_leaf_reg':10,
                                     'loss_function':'Logloss','verbose':False,'random_seed':SEED,
                                     'thread_count':THREADS,'allow_writing_files':False, **p})
    else:
        raise ValueError(f'Неизвестная модель: {model_type}')
    return Pipeline([('preprocessor',make_preprocessor(feature_set)),('classifier',est)])


@dataclass(frozen=True)
class Trial:
    name: str
    family: str
    features: str
    params: dict = field(default_factory=dict)
    first_year: int = 2018


def experiment_plan():
    """Ограниченный перебор гипотез; без использования тестовых метрик."""
    trials=[]
    for fs in ('basic','extended'):
        for c in (0.01,0.1,1.0):
            trials.append(Trial(f'LR_{fs}_C{c}','logistic',fs,{'C':c}))
        trials.append(Trial(f'LR_{fs}_weighted','logistic',fs,{'C':0.03,'class_weight':'balanced'}))
    for fs in ('compact','enriched','tokens'):
        for c in (0.03,0.3):
            trials.append(Trial(f'LR_{fs}_C{c}','logistic',fs,{'C':c}))
    for fs in ('basic','extended','enriched'):
        trials.append(Trial(f'RF_{fs}_shallow','forest',fs,{'max_depth':5,'min_samples_leaf':35}))
        trials.append(Trial(f'CB_{fs}_shallow','catboost',fs,{'depth':4,'iterations':300}))
    trials.extend([
        Trial('RF_enriched_weighted','forest','enriched',{'max_depth':7,'min_samples_leaf':30,'class_weight':'balanced_subsample'}),
        Trial('CB_enriched_regularized','catboost','enriched',{'depth':5,'iterations':450,'l2_leaf_reg':20,'learning_rate':0.025}),
        Trial('CB_extended_weighted','catboost','extended',{'depth':4,'iterations':250,'scale_pos_weight':8}),
        Trial('CB_tokens','catboost','tokens',{'depth':4,'iterations':300}),
        Trial('LR_enriched_recent','logistic','enriched',{'C':0.03},2020),
        Trial('CB_enriched_recent','catboost','enriched',{'depth':4,'iterations':300},2020),
        # Проверяем только гипотезу смены режима в исторических данных.
        Trial('LR_enriched_2021','logistic','enriched',{'C':0.03},2021),
        Trial('CB_enriched_2021','catboost','enriched',{'depth':4,'iterations':300},2021),
        Trial('LR_enriched_2022','logistic','enriched',{'C':0.03},2022),
        Trial('CB_enriched_2022','catboost','enriched',{'depth':4,'iterations':300},2022),
    ])
    assert len({t.name for t in trials})==len(trials)
    return trials


def observed_labels(raw, history, cutoff):
    """Офферы, зафиксированные строго до cutoff. Даты не входят в признаки.

    Позднее появившиеся офферы на дату отсечения ещё не известны;
    такие истории не удаляются выборочно по будущему таргету.
    """
    cols=['job_offer_proposed_date','job_offer_accepted_date']
    dates=history.set_index('application_id')[cols].apply(pd.to_datetime,errors='coerce',format='%Y-%m-%d')
    event=dates.min(axis=1).reindex(raw['application_id']).set_axis(raw.index)
    return (event.notna() & event.lt(pd.Timestamp(cutoff))).astype(int)


def skill_coverage_scores(X):
    return X['job_skill_coverage'].where(X['skills_both_known'].eq(1),-1).fillna(-1).to_numpy(float)


def top_fraction(y,s,fraction=0.1):
    """Ожидаемая точность при случайном разрешении равных баллов на границе top-K."""
    y=np.asarray(y,dtype=int); s=np.asarray(s,dtype=float)
    k=max(1,int(np.ceil(fraction*len(y))))
    threshold=np.partition(s,len(s)-k)[len(s)-k]
    above=s>threshold; tied=s==threshold
    hits=float(y[above].sum()+(k-above.sum())*y[tied].mean())
    return {'top_k':k,'precision_at_10pct':hits/k,'recall_at_10pct':hits/y.sum() if y.sum() else np.nan,
            'lift_at_10pct':hits/k/y.mean() if y.mean() else np.nan}


def evaluate(y,s,probabilistic=True):
    y=np.asarray(y,dtype=int); s=np.asarray(s,dtype=float)
    if len(y)==0 or len(y)!=len(s) or not np.isfinite(s).all():
        raise ValueError('Некорректные метки или оценки')
    if probabilistic and not ((s>=0)&(s<=1)).all():
        raise ValueError('Оценки вероятностей вне [0,1]')
    both=np.unique(y).size==2
    return {'n':len(y),'offers':int(y.sum()),'rate':float(y.mean()),
            'ap':float(average_precision_score(y,s)) if both else np.nan,
            'roc_auc':float(roc_auc_score(y,s)) if both else np.nan,
            'brier':float(brier_score_loss(y,s)) if probabilistic else np.nan,
            'logloss':float(log_loss(y,s,labels=[0,1])) if probabilistic else np.nan,
            **top_fraction(y,s)}


def run_experiment(trial, X_train, y_train, X_val, y_val, years, new_mask):
    mask=np.asarray(years,dtype=int)>=trial.first_year
    model=make_model(trial.family,trial.features,trial.params)
    start=perf_counter(); model.fit(X_train.loc[mask],np.asarray(y_train)[mask]); seconds=perf_counter()-start
    train_score=model.predict_proba(X_train.loc[mask])[:,1]
    val_score=model.predict_proba(X_val)[:,1]
    a=evaluate(np.asarray(y_train)[mask],train_score); b=evaluate(y_val,val_score)
    c=evaluate(np.asarray(y_val)[new_mask],val_score[new_mask])
    row={'trial':trial.name,'family':trial.family,'features':trial.features,'params':str(trial.params),
         'first_year':trial.first_year,'n_train':int(mask.sum()),'train_offers':int(np.asarray(y_train)[mask].sum()),
         'n_features':len(model.named_steps['preprocessor'].get_feature_names_out()),'seconds':seconds,
         'train_ap':a['ap'],'train_ap_lift':a['ap']/a['rate'],
         'val_ap':b['ap'],'val_ap_lift':b['ap']/b['rate'],'val_roc_auc':b['roc_auc'],
         'val_brier':b['brier'],'val_logloss':b['logloss'],'val_precision10':b['precision_at_10pct'],
         'val_recall10':b['recall_at_10pct'],'val_lift10':b['lift_at_10pct'],
         'strict_val_ap':c['ap'],'strict_val_ap_lift':c['ap']/c['rate']}
    return model,row,val_score


def _logit(scores):
    s=np.clip(np.asarray(scores,dtype=float),1e-6,1-1e-6)
    return np.log(s/(1-s)).reshape(-1,1)


def fit_calibrator(scores,y):
    """Сигмоидная калибровка (одномерная регуляризованная регрессия)."""
    return LogisticRegression(C=1.0,solver='lbfgs',max_iter=1000).fit(_logit(scores),np.asarray(y))


def calibrate(calibrator,scores):
    return calibrator.predict_proba(_logit(scores))[:,1]


def crossfit_calibration(scores,y,groups):
    s=np.asarray(scores); y=np.asarray(y); groups=np.asarray(groups)
    result=np.empty(len(y),dtype=float)
    for train,valid in GroupKFold(n_splits=5).split(s,y,groups):
        result[valid]=calibrate(fit_calibrator(s[train],y[train]),s[valid])
    return result


def group_bootstrap_ap(y,s,groups,n_boot=250,seed=SEED):
    """Парный бутстрэп целых групп кандидатов; CI условен на фиксированной модели."""
    y=np.asarray(y); s=np.asarray(s); groups=np.asarray(groups)
    _, inv=np.unique(groups,return_inverse=True)
    n=inv.max()+1; rng=np.random.default_rng(seed); ap=[]; lift=[]
    for _ in range(n_boot):
        weight=np.bincount(rng.integers(0,n,n),minlength=n)[inv]
        if (weight*y).sum()==0 or (weight*(1-y)).sum()==0:
            continue
        rate=np.average(y,weights=weight)
        score=average_precision_score(y,s,sample_weight=weight)
        ap.append(score); lift.append(score/rate)
    return {'AP_low':np.percentile(ap,2.5),'AP_high':np.percentile(ap,97.5),
            'AP_lift_low':np.percentile(lift,2.5),'AP_lift_high':np.percentile(lift,97.5),'n_boot':len(ap)}


def candidate_ranking(y,s,groups):
    """Hit@1 внутри кандидата среди наблюдаемых альтернатив с обоими исходами."""
    df=pd.DataFrame({'y':np.asarray(y),'s':np.asarray(s),'candidate':np.asarray(groups)})
    hits=[]; baseline=[]
    for _,g in df.groupby('candidate',sort=False):
        if g.y.nunique()!=2: continue
        hits.append(g.loc[g.s.eq(g.s.max()),'y'].mean()); baseline.append(g.y.mean())
    return {'candidates_with_both_outcomes':len(hits), 'hit_at_1':np.mean(hits) if hits else np.nan,
            'random_hit_at_1':np.mean(baseline) if baseline else np.nan}


def predict_offer_probability(bundle,raw_profiles):
    """Интерфейс для сервиса: сырые профили с префиксами candidate_/job_."""
    x=make_input(raw_profiles,bundle['feature_set'])
    return calibrate(bundle['calibrator'],bundle['model'].predict_proba(x)[:,1])
