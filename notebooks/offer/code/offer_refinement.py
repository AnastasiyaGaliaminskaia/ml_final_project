"""Уточнение признаков и оценки оффера JTH (development 2018–2023).

Фиксированные конфигурации, без нового поиска параметров. CatBoost сохраняется
основным кандидатом; расширенный stacking — альтернативная модель.
"""
from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from catboost import CatBoostClassifier
from offer_training import make_input, make_model, observed_labels, evaluate, candidate_ranking, SEED, THREADS
from offer_ensembles import (make_ensemble_input, reached_labels, fit_monotone_stack, apply_stack,
                             fit_probability_calibrator, apply_probability_calibrator,
                             paired_bootstrap_delta, _skill_key)
YEARS=(2020,2021,2022,2023)
BASELINE='CB_recent'
HORIZON=90
DOC_FIELDS={
 'tech': ('skills','llm_hard_skills','llm_programming_languages','llm_tools_technologies'),
 'role': ('job_category','llm_job_category','expertise_area','llm_expertise_area'),
 'domain': ('llm_industry_domains',), 'cert': ('llm_certifications',),
}

def terms(values):
    out=set()
    for v in values:
        if pd.isna(v): continue
        for x in str(v).split(';'):
            x=x.strip().casefold()
            if x and not x.startswith('_rare'):
                x=_skill_key(x)
                if x: out.add(x)
    return out

def split_terms(text): return text.split(';') if text else []
def _doc(s): return ';'.join(sorted(s))
def event_dates(raw,history):
    h=history.set_index('application_id')
    a=h[['job_offer_proposed_date','job_offer_accepted_date']].apply(pd.to_datetime,errors='coerce',format='%Y-%m-%d').min(axis=1)
    e=pd.to_datetime(h['end_of_process_date'],errors='coerce',format='%Y-%m-%d')
    return a.reindex(raw.application_id).set_axis(raw.index),e.reindex(raw.application_id).set_axis(raw.index)

def profile_input(raw,plus):
    x=plus.copy(); docs=pd.DataFrame(index=raw.index)
    for label,fields in DOC_FIELDS.items():
        a=[terms(v) for v in raw[['candidate_'+f for f in fields]].itertuples(index=False,name=None)]
        b=[terms(v) for v in raw[['job_'+f for f in fields]].itertuples(index=False,name=None)]
        docs[label+'_c']=[_doc(t) for t in a]; docs[label+'_j']=[_doc(t) for t in b]
        docs[label+'_shared']=[_doc(c&j) for c,j in zip(a,b)]
        x['refined_'+label+'_coverage']=[len(c&j)/len(j) if c and j else np.nan for c,j in zip(a,b)]
        x['refined_'+label+'_jaccard']=[len(c&j)/len(c|j) if c and j else np.nan for c,j in zip(a,b)]
    for f in ('candidate_llm_number_of_previous_positions','candidate_llm_number_of_unique_employers',
              'candidate_llm_number_of_career_gaps','candidate_llm_average_job_duration_months'):
        if 'duration' in f:
            x['refined_'+f]=pd.to_numeric(raw[f].astype('string').str.extract(r'^(?:>=\s*)?(\d+)',expand=False),errors='coerce').astype(float)
        else: x['refined_'+f]=pd.to_numeric(raw[f],errors='coerce').astype(float)
    for f in ('candidate_llm_startup_experience','candidate_llm_large_company_experience',
              'candidate_llm_remote_work_experience','job_llm_is_startup','job_llm_is_large_company','job_llm_remote_possible'):
        x['refined_'+f]=raw[f].astype('string').str.lower().map({'true':1.,'false':0.,'1':1.,'0':0.}).astype(float)
    for stem,c,j in [('startup','candidate_llm_startup_experience','job_llm_is_startup'),('large','candidate_llm_large_company_experience','job_llm_is_large_company')]:
        a=x['refined_'+c]; b=x['refined_'+j]; x['refined_'+stem+'_match']=(a*b).where(a.notna()&b.notna())
    return x,docs

class FoldFeatures:
    """Словарь, IDF, медианы и категории обучаются только на train фолда."""
    def fit(self,x,docs):
        self.vectors={}
        for field in DOC_FIELDS:
            tr=pd.concat([docs[field+'_c'],docs[field+'_j']],ignore_index=True)
            if not tr.str.len().gt(0).any(): continue
            v=TfidfVectorizer(tokenizer=split_terms,token_pattern=None,lowercase=False,min_df=3,max_features=2000,dtype=np.float32)
            try: v.fit(tr)
            except ValueError: continue
            self.vectors[field]=v
        self.catcols=x.select_dtypes(exclude=['number','bool']).columns.tolist()
        self.fit_index_=x.index.copy(); a,_=self._make(x,docs)
        self.numcols=a.select_dtypes(include=['number','bool']).columns.tolist()
        self.num=Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler())]).fit(a[self.numcols])
        self.cat=OneHotEncoder(handle_unknown='ignore',min_frequency=25,sparse_output=True,dtype=np.float32).fit(self._cat(a))
        return self
    def _cat(self,a): return a[self.catcols].astype('string').fillna('__missing__').astype(str)
    def _make(self,x,docs):
        a=x.copy(); matrices=[]
        for field,v in self.vectors.items():
            c=v.transform(docs[field+'_c']); j=v.transform(docs[field+'_j']); sh=v.transform(docs[field+'_shared'])
            cos=np.asarray(c.multiply(j).sum(axis=1)).ravel(); known=(c.getnnz(axis=1)>0)&(j.getnnz(axis=1)>0)
            a['refined_'+field+'_cosine']=np.where(known,cos,np.nan)
            shared=j.multiply(c.sign()); weighted=np.asarray(shared.sum(axis=1)).ravel(); denom=np.asarray(j.sum(axis=1)).ravel()
            a['refined_'+field+'_idf_coverage']=np.divide(weighted,denom,out=np.full(len(a),np.nan,dtype=float),where=known&(denom>0))
            matrices.extend([c,j,sh])
        return a,matrices
    def transform(self,x,docs):
        a,mat=self._make(x,docs)
        nums=self.num.transform(a[self.numcols]).astype(np.float32); cats=self.cat.transform(self._cat(a))
        linear=sparse.hstack([sparse.csr_matrix(nums),cats],format='csr'); text=sparse.hstack([linear,*mat],format='csr')
        native=a.copy()
        for c in self.catcols: native[c]=self._cat(a)[c]
        native[self.numcols]=native[self.numcols].astype(float)
        return {'native':native,'linear':linear,'text':text,'dense':linear.toarray()}


# Фиксированный состав ансамбля из дополнительного исследования.
STACK_COLUMNS = ('CB_recent','LR_recent','CB_native','LR_TFIDF','HGB_match','cascade_LR')
CHALLENGER = 'stack_refined'
PRIMARY = BASELINE


def _profile_inputs(raw):
    enriched = make_input(raw,'enriched')
    x,docs = profile_input(raw,make_ensemble_input(raw,'match_plus'))
    forbidden = ('salary','nationality','age_bucket','llm_sex','zipcode','target','interview','offer')
    assert not any(c.endswith(('_id','_date')) or any(t in c for t in forbidden) for c in x)
    assert x.index.equals(raw.index) and docs.index.equals(raw.index)
    return enriched,x,docs


def _fit_fold(dev,history,inputs,year):
    enriched,x,docs=inputs
    tr=dev[dev.split_year.lt(year)]; va=dev[dev.split_year.eq(year)]
    ix,vi=tr.index,va.index
    cutoff=pd.Timestamp(f'{year}-01-01')
    y=observed_labels(tr,history,cutoff).to_numpy(int)
    reach=reached_labels(tr,history,cutoff)
    assert (y<=reach).all() and len(set(ix)&set(vi))==0
    packs={}; scores=pd.DataFrame(index=vi); train_rows=[]
    for name,family,params,window,target in [
        ('CB_recent','catboost',{'depth':4,'iterations':300},3,'offer'),
        ('LR_recent','logistic',{'C':.03},2,'offer'),
        ('reach_LR','logistic',{'C':.1},3,'reach'),
        ('cond_LR','logistic',{'C':.03},3,'cond')]:
        mask=tr.split_year.ge(year-window).to_numpy(bool)
        t=reach if target=='reach' else y
        if target=='cond': mask &= reach.astype(bool)
        model=make_model(family,'enriched',params)
        model.fit(enriched.loc[ix[mask]],t[mask])
        scores[name]=model.predict_proba(enriched.loc[vi])[:,1]
        packs[name]=model
        train_rows.append({'year':year,'model':name,'target':target,'train_n':int(mask.sum()),'train_rate':t[mask].mean(),'train_ap':average_precision_score(t[mask],model.predict_proba(enriched.loc[ix[mask]])[:,1])})
    # Словарь и IDF обучаются на всех предшествующих профилях, классификаторы — на последних 3 годах.
    ff=FoldFeatures().fit(x.loc[ix],docs.loc[ix]); assert not set(ff.fit_index_)&set(vi)
    mt=ff.transform(x.loc[ix],docs.loc[ix]); mv=ff.transform(x.loc[vi],docs.loc[vi])
    mask=tr.split_year.ge(year-3).to_numpy(bool)
    for name,mode,model in [
        ('LR_TFIDF','text',LogisticRegression(C=.1,solver='lbfgs',max_iter=1500,random_state=SEED)),
        ('CB_native','native',CatBoostClassifier(depth=4,iterations=300,learning_rate=.04,l2_leaf_reg=12,random_seed=SEED,verbose=False,thread_count=THREADS,allow_writing_files=False,cat_features=ff.catcols)),
        ('HGB_match','dense',HistGradientBoostingClassifier(max_leaf_nodes=7,max_iter=150,learning_rate=.05,min_samples_leaf=40,l2_regularization=8,early_stopping=False,random_state=SEED))]:
        a=mt[mode]; at=a.iloc[mask] if isinstance(a,pd.DataFrame) else a[mask]
        model.fit(at,y[mask]); scores[name]=model.predict_proba(mv[mode])[:,1]
        packs[name]=model
        train_rows.append({'year':year,'model':name,'target':'offer','train_n':int(mask.sum()),'train_rate':y[mask].mean(),'train_ap':average_precision_score(y[mask],model.predict_proba(at)[:,1])})
    scores['cascade_LR']=scores.pop('reach_LR')*scores.pop('cond_LR')
    return scores,{'models':packs,'features':ff},train_rows


def horizon90(raw,history,cutoff):
    """Только истории с полными 90 днями до отсечения; не подмена основного таргета."""
    cutoff=pd.Timestamp(cutoff)
    event,_=event_dates(raw,history)
    lag=(event-raw.split_date).dt.days
    mature=raw.split_date.le(cutoff-pd.Timedelta(days=HORIZON+1)).to_numpy(bool)
    labels=(lag.between(0,HORIZON)&event.lt(cutoff)).astype(int).to_numpy()
    return mature,labels


def run_refinement(dev,history,verbose=True):
    """Только development. 2020 нужен для метаобучения 2021, 2021–23 — сравнение."""
    if not dev.split_year.between(2018,2023).all() or not dev.application_id.is_unique:
        raise ValueError('Ожидаются только уникальные development-истории 2018–2023')
    history=history.loc[history.application_id.isin(dev.application_id)].copy()
    inputs=_profile_inputs(dev); prev=[]; folds={}; rows=[]; trainrows=[]
    for year in YEARS:
        start=perf_counter(); tr=dev[dev.split_year.lt(year)]; va=dev[dev.split_year.eq(year)]
        y=observed_labels(va,history,f'{year+1}-01-01').to_numpy(int)
        with threadpool_limits(limits=THREADS):
            s,pack,train=_fit_fold(dev,history,inputs,year)
            if prev:
                oof=pd.concat(prev); assert oof.year.max()<year and not set(oof.index)&set(s.index)
                meta=fit_monotone_stack(oof,oof.y.to_numpy(),STACK_COLUMNS,penalty=.01)
                s[CHALLENGER]=apply_stack(meta,s); pack['meta']=meta
        prior=observed_labels(tr,history,f'{year}-01-01').mean(); s['Dummy']=prior
        nc=~va.candidate_id.isin(tr.candidate_id).to_numpy(); nj=~va.job_id.isin(tr.job_id).to_numpy()
        mature,y90=horizon90(va,history,f'{year+1}-01-01')
        for name in s:
            a=s[name].to_numpy(); z=evaluate(y,a); cn=evaluate(y[nc],a[nc]); jn=evaluate(y[nj],a[nj]); hh=evaluate(y90[mature],a[mature])
            rows.append({'year':year,'model':name,**z,'ap_lift':z['ap']/z['rate'],
                         'new_candidate_ap':cn['ap'],'new_candidate_n':cn['n'],'new_candidate_offers':cn['offers'],
                         'new_job_ap':jn['ap'],'new_job_n':jn['n'],'new_job_offers':jn['offers'],
                         'h90_ap':hh['ap'],'h90_n':hh['n'],'h90_offers':hh['offers'],
                         **candidate_ranking(y,a,va.candidate_id)})
        prev.append(s.loc[:,list(STACK_COLUMNS)].assign(y=y,year=year))
        folds[year]={'scores':s,'y':y,'groups':va.candidate_id.to_numpy(),'mature':mature,'y90':y90}
        trainrows.extend(train)
        if verbose: print(f'{year}: {len(va)} историй, {y.sum()} офферов, {perf_counter()-start:.1f} с',flush=True)
    return {'metrics':pd.DataFrame(rows),'train':pd.DataFrame(trainrows),'folds':folds,'pack':pack}


def forward_calibration(result):
    """Калибратор только на OOF более ранних лет. Constant — честный prior из тех же меток."""
    rows=[]
    for year in (2021,2022,2023):
        f=result['folds'][year]
        for name in (PRIMARY,CHALLENGER):
            earlier=[p for k,p in result['folds'].items() if k<year and name in p['scores']]
            if not earlier: continue
            y0=np.concatenate([p['y'] for p in earlier]); s0=np.concatenate([p['scores'][name].to_numpy() for p in earlier])
            p=f['scores'][name].to_numpy(); y=f['y']; cal=fit_probability_calibrator(s0,y0)
            for method,pred in [('raw',p),('forward_sigmoid',apply_probability_calibrator(cal,p)),('prior',np.full(len(y),y0.mean()))]:
                rows.append({'year':year,'model':name,'method':method,'calibration_n':len(y0),'calibration_offers':int(y0.sum()),'mean_prediction':pred.mean(),**evaluate(y,pred)})
    return pd.DataFrame(rows)


def comparison_interval(result,year=2023):
    f=result['folds'][year]
    return paired_bootstrap_delta(f['y'],f['scores'][CHALLENGER],f['scores'][PRIMARY],f['groups'])


def freeze_bundle(result,configuration=PRIMARY):
    """Фиксация до test. Базовые модели до 01.01.2023, калибратор на 2023 OOF.

    Это не доказательство надёжности калибровки: перенос проверяется отдельно.
    """
    if configuration not in (PRIMARY,CHALLENGER): raise ValueError(configuration)
    f=result['folds'][2023]; pack=result['pack']
    cal=fit_probability_calibrator(f['scores'][configuration].to_numpy(),f['y'])
    if configuration==PRIMARY:
        pack={'models':{PRIMARY:pack['models'][PRIMARY]}}
    return {'configuration':configuration,'pack':pack,'calibrator':cal,'train_cutoff':'2023-01-01','calibration_cutoff':'2024-01-01','target':'recorded_offer_as_of_cutoff','schema_version':1}


def predict_offer_score(bundle,raw_profiles):
    pack=bundle['pack']; models=pack['models']
    enriched=make_input(raw_profiles,'enriched')
    if bundle['configuration']==PRIMARY:
        return models[PRIMARY].predict_proba(enriched)[:,1]
    _,x,docs=_profile_inputs(raw_profiles); mats=pack['features'].transform(x,docs)
    scores=pd.DataFrame(index=raw_profiles.index)
    for name in ('CB_recent','LR_recent','reach_LR','cond_LR'):
        scores[name]=models[name].predict_proba(enriched)[:,1]
    for name,mode in [('LR_TFIDF','text'),('CB_native','native'),('HGB_match','dense')]:
        scores[name]=models[name].predict_proba(mats[mode])[:,1]
    scores['cascade_LR']=scores.pop('reach_LR')*scores.pop('cond_LR')
    return apply_stack(pack['meta'],scores)


def predict_offer_probability(bundle,raw_profiles):
    return apply_probability_calibrator(bundle['calibrator'],predict_offer_score(bundle,raw_profiles))
