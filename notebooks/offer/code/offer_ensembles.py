"""Финальный отбор модели оффера JTH: forward OOF, ансамбли, каскад.

Опирается на offer_training.py (коммит 4). История используется только для
меток и дат отсечения; ни ID, ни этапы отбора не входят в признаки.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
import re

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from offer_training import (SEED, THREADS, make_input, feature_columns, make_model,
                            observed_labels, skill_terms, evaluate, candidate_ranking)

BASELINE = 'CB_recent'
YEARS = (2020, 2021, 2022, 2023)
TECH_FIELDS = ('skills', 'llm_hard_skills', 'llm_programming_languages', 'llm_tools_technologies')
REQUIREMENTS = (
    ('freelance', 'llm_freelance_experience', 'llm_required_freelance_experience'),
    ('contract', 'llm_contract_experience', 'llm_required_contract_experience'),
    ('international', 'llm_international_work_experience', 'llm_required_international_work_experience'),
    ('leadership', 'llm_leadership_experience', 'llm_required_leadership_experience'),
    ('client_facing', 'llm_client_facing_role', 'llm_client_facing_role'),
)
# Не смешиваем признаки пола, возраста, национальности, географии, зарплаты, ID.
PLUS_NUM = ('tech_union_candidate_count', 'tech_union_job_count', 'tech_union_overlap',
            'tech_union_coverage', 'tech_union_jaccard', 'tech_union_known',
            'tech_cross_coverage', 'requirement_count', 'requirement_shortfall',
            'requirement_known_count', *(f'req_{name}_unmet' for name, _, _ in REQUIREMENTS))
PLUS_CAT = ('candidate_llm_primary_category', 'job_llm_primary_category',
            'candidate_llm_primary_expertise', 'job_llm_primary_expertise')


def _skill_key(term):
    # Нормализация написания; C++, C# и C намеренно различаются.
    v = re.sub(r'[\s_-]+', '', term.casefold())
    aliases = {'amazonwebservices': 'aws', 'microsoftazure': 'azure',
               'googlecloudplatform': 'gcp', 'javascript': 'js', 'typescript': 'ts',
               'postgresql': 'postgres', 'kubernetes': 'k8s', 'microsoftsqlserver': 'sqlserver'}
    return aliases.get(v, v)


def _tech_set(values):
    return {_skill_key(t) for v in values for t in skill_terms(v) if _skill_key(t)}


def _bool(series):
    return series.astype('string').str.strip().str.lower().map({'true': 1., 'false': 0., '1': 1., '0': 0.}).astype(float)


def make_ensemble_input(raw, feature_set='enriched'):
    """Детерминированные признаки. Все обучаемые преобразования внутри Pipeline."""
    if feature_set != 'match_plus':
        return make_input(raw, feature_set)
    x = make_input(raw, 'enriched').copy()
    left = raw[['candidate_'+f for f in TECH_FIELDS]].itertuples(index=False, name=None)
    right = raw[['job_'+f for f in TECH_FIELDS]].itertuples(index=False, name=None)
    vals = []
    for a, b in zip(left, right):
        ca, jb = _tech_set(a), _tech_set(b)
        jo = _tech_set(b[:1])
        known = bool(ca and jb)
        inter = len(ca & jb)
        vals.append((len(ca), len(jb), inter if known else np.nan,
                     inter/len(jb) if known else np.nan,
                     inter/len(ca | jb) if known else np.nan, int(known),
                     len(ca & jo)/len(jo) if ca and jo else np.nan))
    for i, col in enumerate(PLUS_NUM[:7]):
        x[col] = np.asarray(vals)[:, i]
    reqs, unmet, knowns = [], [], []
    for name, cand, job in REQUIREMENTS:
        c, j = _bool(raw['candidate_'+cand]), _bool(raw['job_'+job])
        known = j.notna() & (j.eq(0) | c.notna())
        u = (j.eq(1) & c.eq(0)).astype(float).where(known)
        reqs.append(j); unmet.append(u); knowns.append(known.astype(int))
        x[f'req_{name}_unmet'] = u
    x['requirement_count'] = pd.concat(reqs, axis=1).sum(axis=1, min_count=1)
    x['requirement_shortfall'] = pd.concat(unmet, axis=1).sum(axis=1, min_count=1)
    x['requirement_known_count'] = pd.concat(knowns, axis=1).sum(axis=1)
    for side in ('candidate','job'):
        for suffix, source in [('category','llm_job_category'), ('expertise','llm_expertise_area')]:
            x[f'{side}_llm_primary_{suffix}'] = raw[f'{side}_{source}'].map(
                lambda v: min(skill_terms(v), default=np.nan))
    num, cat, _ = feature_columns('enriched')
    return x.loc[:, [*num, *PLUS_NUM, *cat, *PLUS_CAT]]


def _plus_preprocessor():
    num, cat, _ = feature_columns('enriched')
    return Pipeline([
        ('encode', ColumnTransformer([
            ('num', Pipeline([('impute', SimpleImputer(strategy='constant', fill_value=0., keep_empty_features=True)),
                              ('scale', StandardScaler())]), [*num,*PLUS_NUM]),
            ('cat', Pipeline([('impute', SimpleImputer(strategy='constant', fill_value='__missing__', keep_empty_features=True)),
                              ('onehot', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=50,
                                                       sparse_output=False, dtype=np.float32))]), [*cat,*PLUS_CAT])
        ], remainder='drop', sparse_threshold=0)),
        ('drop_train_constant', VarianceThreshold(0.))])


@dataclass(frozen=True)
class Component:
    name: str
    family: str
    features: str
    params: dict
    window: int | None = None  # число полных предыдущих лет; None = вся история
    target: str = 'offer'      # offer / reached / conditional


def component_plan():
    """Фиксированный короткий список: чемпионы коммита 4 и 2 новые гипотезы."""
    return (
        Component('CB_recent','catboost','enriched',{'depth':4,'iterations':300},3),
        Component('LR_recent','logistic','enriched',{'C':0.03},2),
        Component('RF_weighted','forest','enriched',{'max_depth':7,'min_samples_leaf':30,
                                                    'class_weight':'balanced_subsample'}),
        Component('LR_all','logistic','enriched',{'C':0.3}),
        Component('LR_match','logistic','match_plus',{'C':0.03},3),
        Component('CB_match','catboost','match_plus',{'depth':4,'iterations':300},3),
        Component('reach_LR','logistic','enriched',{'C':0.1},3,'reached'),
        Component('reach_CB','catboost','enriched',{'depth':4,'iterations':250},3,'reached'),
        Component('cond_LR','logistic','enriched',{'C':0.03},3,'conditional'),
    )


def make_component(spec):
    model = make_model(spec.family, 'enriched' if spec.features=='match_plus' else spec.features, spec.params)
    if spec.features=='match_plus':
        model.set_params(preprocessor=_plus_preprocessor())
    return model


def reached_labels(raw, history, cutoff):
    """Интервью/более поздний датированный этап, в том числе оффер, до cutoff.

    Это вспомогательный наблюдаемый таргет, не тождественный метке Насти.
    Учитываем только даты, не last_stage_reached без исторической даты.
    """
    cols = ['1st_interview_date','2nd_interview_date','3rd_interview_date','4th_interview_date',
            'job_offer_proposed_date','job_offer_accepted_date']
    dates = history.set_index('application_id')[cols].apply(pd.to_datetime, errors='coerce', format='%Y-%m-%d')
    event = dates.min(axis=1).reindex(raw.application_id).set_axis(raw.index)
    return (event.notna() & event.lt(pd.Timestamp(cutoff))).astype(int).to_numpy()


def _prob(s):
    return np.clip(np.asarray(s, dtype=float), 1e-6, 1-1e-6)


def _correct_weighted(s, odds_multiplier):
    """Приближённое снятие веса класса (у balanced_subsample веса по деревьям)."""
    return expit(logit(_prob(s)) - np.log(odds_multiplier))


def fit_components(raw, history, inputs, year):
    """На прогноз года year обучаем только на предыдущих годах, метки as-of year."""
    before = raw.split_year.lt(year).to_numpy(dtype=bool)
    valid = raw.split_year.eq(year).to_numpy(dtype=bool)
    assert before.any() and valid.any() and not (before & valid).any()
    tr = raw.loc[before]
    cutoff = f'{year}-01-01'
    y = observed_labels(tr, history, cutoff).to_numpy(dtype=int)
    reach = reached_labels(tr, history, cutoff)
    assert (y <= reach).all()
    years = tr.split_year.to_numpy(dtype=int)
    packs, scores, audit = {}, {}, []
    with threadpool_limits(limits=THREADS):
        for spec in component_plan():
            mask = np.ones(len(tr), dtype=bool) if spec.window is None else years >= max(2018,year-spec.window)
            if spec.target=='conditional':
                mask &= reach.astype(bool)
            target = reach if spec.target=='reached' else y
            t = target[mask]
            assert np.unique(t).size==2, (year,spec.name)
            xt = inputs[spec.features].loc[tr.index[mask]]
            xv = inputs[spec.features].loc[raw.index[valid]]
            model = make_component(spec)
            start = perf_counter(); model.fit(xt,t); seconds = perf_counter()-start
            p = model.predict_proba(xv)[:,1]
            pt = model.predict_proba(xt)[:,1]
            factor = (len(t)-t.sum())/t.sum() if spec.name=='RF_weighted' else 1.
            if factor!=1.:
                p,pt = _correct_weighted(p,factor),_correct_weighted(pt,factor)
            packs[spec.name] = {'model':model, 'features':spec.features, 'odds_multiplier':float(factor)}
            scores[spec.name] = p
            audit.append({'year':year,'component':spec.name,'target':spec.target,'train_n':len(t),
                          'train_positives':int(t.sum()),'first_year':int(years[mask].min()),
                          'last_year':int(years[mask].max()),'train_rate':float(t.mean()),
                          'train_ap':average_precision_score(t,pt),'seconds':seconds})
    scores = pd.DataFrame(scores,index=raw.index[valid])
    assert scores.index.is_unique and np.isfinite(scores.to_numpy()).all()
    return packs,scores,pd.DataFrame(audit)


# Все веса voting фиксированы до обучения, не подбираются по 2023.
DIRECT = ('CB_recent','LR_recent','RF_weighted','LR_all','LR_match','CB_match')
CASCADE = ('cascade_LR','cascade_CB')
STACK3 = ('CB_recent','LR_recent','RF_weighted')
STACK6 = ('CB_recent','LR_recent','RF_weighted','LR_match','CB_match','cascade_CB')
FIXED_BLEND = {
    'vote_CB_LR': (('CB_recent','LR_recent'),(0.5,0.5),'arithmetic'),
    'vote_3': (STACK3,(1/3,1/3,1/3),'arithmetic'),
    'logit_vote_3': (STACK3,(1/3,1/3,1/3),'logit'),
    'vote_match': (('CB_match','LR_match'),(0.5,0.5),'arithmetic'),
    'vote_windows': (('CB_recent','LR_recent','LR_all'),(1/3,1/3,1/3),'arithmetic'),
    'vote_direct_cascade': (('CB_recent','LR_recent','cascade_CB'),(1/3,1/3,1/3),'arithmetic'),
    'vote_diverse': (STACK6,(1/6,)*6,'logit'),
}
STACKS = {'stack_3':STACK3, 'stack_6':STACK6}


def add_cascades(scores):
    s = scores.copy()
    s['cascade_LR'] = s['reach_LR'] * s['cond_LR']
    s['cascade_CB'] = s['reach_CB'] * s['cond_LR']
    return s


def fit_monotone_stack(scores, y, columns, penalty=0.01):
    """Неотрицательные веса логитов, L2 к равным весам. Никакого подбора penalty.

    Обучение исключительно на forward OOF предыдущих лет. Перехват свободен.
    Средний log loss + penalty * ||w - 1/d||² / 2.
    """
    X = logit(_prob(scores.loc[:,list(columns)].to_numpy()))
    y = np.asarray(y,dtype=float)
    if np.unique(y).size!=2: raise ValueError('Метаобучение требует оба класса')
    d = X.shape[1]; center = np.full(d,1/d)
    def loss_grad(theta):
        b,w = theta[0],theta[1:]; z = b + X@w; residual = expit(z)-y
        loss = np.mean(np.logaddexp(0,z)-y*z)+penalty*np.sum((w-center)**2)/2
        grad = np.r_[residual.mean(), X.T@residual/len(y)+penalty*(w-center)]
        return loss,grad
    init = np.r_[logit(y.mean()) - np.mean(X@center), center]
    with threadpool_limits(limits=THREADS):
        opt = minimize(loss_grad, init, method='L-BFGS-B', jac=True,
                       bounds=[(None,None)]+[(0.,None)]*d, options={'maxiter':500,'ftol':1e-12})
    if not opt.success or not np.isfinite(opt.x).all():
        raise RuntimeError(f'Оптимизация stacking: {opt.message}')
    return {'columns':tuple(columns),'intercept':float(opt.x[0]),'weights':opt.x[1:].copy(), 'penalty':penalty}


def apply_stack(meta, scores):
    return expit(meta['intercept'] + logit(_prob(scores.loc[:,list(meta['columns'])].to_numpy()))@meta['weights'])


def score_candidates(scores, metas=None):
    s = add_cascades(scores)
    out = s.loc[:,[*DIRECT,*CASCADE]].copy()
    for name,(cols,weights,method) in FIXED_BLEND.items():
        a = s.loc[:,list(cols)].to_numpy()
        out[name] = a@weights if method=='arithmetic' else expit(logit(_prob(a))@weights)
    for name,meta in (metas or {}).items():
        out[name] = apply_stack(meta,s)
    return out


def evaluate_forward(raw, history, inputs):
    """2020–2022 OOF, 2023 development validation. Test сюда не передаётся."""
    assert raw.split_year.between(2018,2023).all()
    all_scores, metrics, audits, previous, meta_audit = {}, [], [], [], []
    final_packs, final_metas = None,None
    for year in YEARS:
        packs, s, audit = fit_components(raw,history,inputs,year)
        v = raw.loc[s.index]
        cutoff = f'{year+1}-01-01'
        y = observed_labels(v,history,cutoff).to_numpy(dtype=int)
        reach = reached_labels(v,history,cutoff)
        assert (y<=reach).all()
        old = raw.loc[raw.split_year.lt(year)]
        strict = ~v.candidate_id.isin(old.candidate_id).to_numpy()
        metas = {}
        if previous:
            # Все строки метаобучения предшествуют текущему году; их метки
            # зафиксированы до начала текущего года, а base-прогнозы OOF.
            oof = pd.concat(previous)
            assert oof.year.max() < year and oof.index.is_unique
            assert not set(oof.index)&set(s.index)
            for name,cols in STACKS.items():
                metas[name] = fit_monotone_stack(oof,oof.y.to_numpy(),cols)
                meta_audit.append({'year':year,'model':name,'meta_n':len(oof),'meta_offers':int(oof.y.sum()),
                                   **dict(zip(cols,metas[name]['weights']))})
        p = score_candidates(s,metas)
        # Константа только по ранее известным меткам.
        p['Dummy'] = observed_labels(old,history,f'{year}-01-01').mean()
        for name in p:
            a = evaluate(y,p[name]); b = evaluate(y[strict],p[name].to_numpy()[strict])
            metrics.append({'year':year,'model':name,**a,'ap_lift':a['ap']/a['rate'],
                            'strict_ap':b['ap'],'strict_ap_lift':b['ap']/b['rate'],
                            'strict_n':b['n'],'strict_offers':b['offers']})
        # Метрики промежуточного этапа только для диагностики, не выбора оффера.
        for name in ['reach_LR','reach_CB','cond_LR']:
            mask = reach.astype(bool) if name=='cond_LR' else np.ones(len(v),bool)
            target = y if name=='cond_LR' else reach
            a = evaluate(target[mask],s[name].to_numpy()[mask]);
            audit.loc[audit.component.eq(name),'stage_val_ap'] = a['ap']
            audit.loc[audit.component.eq(name),'stage_val_rate'] = a['rate']
        previous.append(add_cascades(s).assign(y=y,year=year))
        all_scores[year]={'components':s,'predictions':p,'y':y,'new_mask':strict,'raw':v}
        audits.append(audit)
        print(f'{year}: {len(v)} историй, {y.sum()} офферов, {reach.sum()} достигли интервью/оффера; '
              f'лучший AP={max(evaluate(y,p[c])["ap"] for c in p):.5f}',flush=True)
        if year==2023:
            final_packs,final_metas=packs,metas
    return {'folds':all_scores,'metrics':pd.DataFrame(metrics),'audit':pd.concat(audits,ignore_index=True),
            'meta_audit':pd.DataFrame(meta_audit),'packs':final_packs,'metas':final_metas}


def dependencies(name):
    if name in DIRECT: return (name,)
    if name=='cascade_LR': return ('reach_LR','cond_LR')
    if name=='cascade_CB': return ('reach_CB','cond_LR')
    cols = FIXED_BLEND[name][0] if name in FIXED_BLEND else STACKS[name]
    return tuple(dict.fromkeys(dep for c in cols for dep in dependencies(c)))


def select_model(metrics):
    """Предзаданный фильтр устойчивости + AP lift за 3 года.

    2023 AP >= baseline CB; new-2023 AP >= 90% baseline; средний lift
    2021–22 >= 90% baseline. Итог: 25/25/50% AP lift по годам.
    При разнице <=0.02 в итоговом lift предпочитаем меньше компонентов.
    2020 только warm-up метамодели. 2023 уже использован в коммите 4.
    """
    m = metrics[metrics.year.isin([2021,2022,2023])].copy()
    tab = m.pivot(index='model',columns='year',values='ap_lift').dropna().rename(columns={2021:'lift_2021',2022:'lift_2022',2023:'lift_2023'})
    v = m[m.year.eq(2023)].set_index('model')
    tab = tab.join(v[['ap','roc_auc','strict_ap','precision_at_10pct','recall_at_10pct','brier','logloss']])
    tab['early_lift']=tab[['lift_2021','lift_2022']].mean(axis=1)
    ref=tab.loc[BASELINE]
    tab['components']=[0 if n=='Dummy' else len(dependencies(n)) for n in tab.index]
    tab['eligible']=(tab.ap>=ref.ap-1e-12)&(tab.strict_ap>=.9*ref.strict_ap)&(tab.early_lift>=.9*ref.early_lift)&(tab.index!='Dummy')
    tab['robust_score']=.25*tab.lift_2021+.25*tab.lift_2022+.5*tab.lift_2023
    eligible=tab[tab.eligible]
    best=eligible.robust_score.max()
    chosen=eligible[eligible.robust_score.ge(best-.02)].sort_values(['components','robust_score','ap'],ascending=[True,False,False]).index[0]
    return chosen,tab.sort_values(['eligible','robust_score','ap'],ascending=False)


def paired_bootstrap_delta(y,a,b,groups,n_boot=500):
    """Парный bootstrap AP(a)-AP(b) целых кандидатов, условный после выбора."""
    y=np.asarray(y); a=np.asarray(a); b=np.asarray(b)
    _,inv=np.unique(np.asarray(groups),return_inverse=True); n=inv.max()+1
    rng=np.random.default_rng(SEED); vals=[]
    for _ in range(n_boot):
        w=np.bincount(rng.integers(0,n,n),minlength=n)[inv]
        if not (w*y).sum() or not (w*(1-y)).sum(): continue
        vals.append(average_precision_score(y,a,sample_weight=w)-average_precision_score(y,b,sample_weight=w))
    return {'delta_ap':average_precision_score(y,a)-average_precision_score(y,b),
            'ci_low':np.percentile(vals,2.5),'ci_high':np.percentile(vals,97.5),'n_boot':len(vals)}


def fit_probability_calibrator(s,y):
    frame=pd.DataFrame({'score':s})
    # Одномерная монотонная логистическая калибровка. Слабый штраф к slope=1.
    return fit_monotone_stack(frame,y,('score',),penalty=.001)


def apply_probability_calibrator(cal,s):
    return apply_stack(cal,pd.DataFrame({'score':np.asarray(s)}))


def crossfit_probability(s,y,groups):
    s=np.asarray(s); y=np.asarray(y); g=np.asarray(groups)
    out=np.full(len(y),np.nan); dummy=np.full(len(y),np.nan)
    for tr,va in GroupKFold(n_splits=5).split(s,y,g):
        assert not set(g[tr])&set(g[va])
        out[va]=apply_probability_calibrator(fit_probability_calibrator(s[tr],y[tr]),s[va])
        dummy[va]=y[tr].mean()
    assert np.isfinite(out).all()
    return out,dummy


def build_bundle(result, name, calibrator):
    """Сохраняются только нужные компоненты; интерфейс принимает сырые профили."""
    return {'configuration':name,'packs':{c:result['packs'][c] for c in dependencies(name)},
            'meta':result['metas'].get(name),'calibrator':calibrator,
            'target':'recorded_offer','train_cutoff':'2023-01-01','calibration_cutoff':'2024-01-01',
            'schema_version':1}


def predict_components(packs,raw_profiles):
    inputs={fs:make_ensemble_input(raw_profiles,fs) for fs in {p['features'] for p in packs.values()}}
    out={}
    for name,pack in packs.items():
        s=pack['model'].predict_proba(inputs[pack['features']])[:,1]
        out[name]=_correct_weighted(s,pack['odds_multiplier']) if pack['odds_multiplier']!=1. else s
    return pd.DataFrame(out,index=raw_profiles.index)


def predict_offer_score(bundle,raw_profiles):
    s=predict_components(bundle['packs'],raw_profiles); name=bundle['configuration']
    if 'cond_LR' in s:
        for stage in ('LR','CB'):
            if 'reach_'+stage in s: s['cascade_'+stage]=s['reach_'+stage]*s['cond_LR']
    if name in s: return s[name].to_numpy()
    if name in FIXED_BLEND:
        cols,weights,method=FIXED_BLEND[name]; a=s.loc[:,list(cols)].to_numpy()
        return a@weights if method=='arithmetic' else expit(logit(_prob(a))@weights)
    return apply_stack(bundle['meta'],s)


def predict_offer_probability(bundle,raw_profiles):
    return apply_probability_calibrator(bundle['calibrator'],predict_offer_score(bundle,raw_profiles))
