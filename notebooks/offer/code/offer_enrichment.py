"""Абляция зарплаты и LSA; не изменяет API оффера."""
from __future__ import annotations
import argparse, hashlib, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, catboost
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits
from offer_quality import load_cohort, InterviewInputs, stage, make_time_fold, logscore, SEED, THREADS
from offer_entity_split import splits, stage_oof, percentile, within, overlap
from offer_training import make_input, make_preprocessor, evaluate, skill_coverage_scores
FIELDS=('skills','llm_hard_skills','llm_tools_technologies','llm_programming_languages')
FLAGS=('job_salary_given','job_daily_rate_given')
FILLED=FLAGS+('job_filled_log','job_salary_fallback')
FULL=FILLED+('cand_salary_log','cand_salary_known','salary_ratio_log')
EMB=('cosine','embedding_known')
VARIANTS={'base':(), 'salary_flags':FLAGS,'salary_actual':FLAGS+('job_actual_log',),'salary_filled':FILLED,'salary_full':FULL,'embedding':EMB,'combined':FULL+EMB}
MODELS=('CatBoost L2=40','LogReg C=.03','Hybrid LR + 75% skills')
def clean_salary(s):
    s=pd.to_numeric(s,errors='coerce');return s.where(s.between(15000,250000))
def salary_features(raw):
    actual=clean_salary(raw.job_salary); estimate=clean_salary(raw.job_llm_salary_estimation_eur_per_year)
    cand=clean_salary(raw.candidate_llm_estimated_salary_eur_per_year); filled=actual.fillna(estimate)
    return pd.DataFrame({'job_salary_given':actual.notna().astype(float),'job_daily_rate_given':pd.to_numeric(raw.job_daily_rate,errors='coerce').gt(0).astype(float),'job_actual_log':np.log(actual),'job_filled_log':np.log(filled),'job_salary_fallback':(actual.isna()&estimate.notna()).astype(float),'cand_salary_log':np.log(cand),'cand_salary_known':cand.notna().astype(float),'salary_ratio_log':np.log(filled)-np.log(cand)},index=raw.index)
def token_document(values):
    return tuple(sorted({t.strip().casefold() for v in values if isinstance(v,str) for t in v.split(';') if t.strip() and not t.strip().casefold().startswith('_rare_') and t.strip().casefold() not in {'nan','none','null','n/a'}}))
def identity(x): return x
class SkillDocuments:
    def __init__(self,raw):
        self.docs={s:pd.Series([token_document(v) for v in raw[[s+'_'+f for f in FIELDS]].itertuples(index=False,name=None)],index=raw.index) for s in ('candidate','job')}
        self.ids={s:raw[s+'_id'] for s in self.docs}
    def fold(self,tr,te):
        assert not set(tr)&set(te)
        corpus=[]
        for s in self.docs:
            d=pd.DataFrame({'id':self.ids[s].loc[tr],'doc':self.docs[s].loc[tr]})
            corpus.extend(d[d.doc.map(bool)].drop_duplicates('id').doc.tolist())
        vec=TfidfVectorizer(analyzer=identity,min_df=5,sublinear_tf=True,dtype=np.float32)
        X=vec.fit_transform(corpus);dim=min(32,X.shape[1]-1,X.shape[0]-1)
        svd=TruncatedSVD(n_components=dim,random_state=42).fit(X)
        def transform(ix):
            em=[];known=[]
            for s in self.docs:
                z=vec.transform(self.docs[s].loc[ix].tolist());v=svd.transform(z)
                known.append((z.getnnz(axis=1)>0)&(np.linalg.norm(v,axis=1)>1e-10));em.append(normalize(v))
            both=known[0]&known[1];co=np.clip(np.sum(em[0]*em[1],axis=1),-1,1)
            return pd.DataFrame({'cosine':np.where(both,co,np.nan),'embedding_known':both.astype(float)},index=ix)
        return transform(tr),transform(te),dict(documents=len(corpus),vocab=X.shape[1],dimensions=dim)
def fit_variant(A,B,extra_a,extra_b,raw,tr,skill_a,skill_b,variant):
    cols=list(VARIANTS[variant])
    if cols:
        imp=SimpleImputer(strategy='median',keep_empty_features=True);sc=StandardScaler()
        A=np.column_stack([A,sc.fit_transform(imp.fit_transform(extra_a[cols]))]);B=np.column_stack([B,sc.transform(imp.transform(extra_b[cols]))])
    y=raw.loc[tr,'y_offer'].to_numpy();result={}
    cb=CatBoostClassifier(iterations=300,depth=4,learning_rate=.04,l2_leaf_reg=40,loss_function='Logloss',verbose=False,random_seed=SEED,thread_count=THREADS,allow_writing_files=False)
    lr=LogisticRegression(C=.03,max_iter=1500,solver='lbfgs',random_state=SEED)
    for name,m in zip(MODELS[:2],(cb,lr)):
        m.fit(A,y);result[name]=m.predict_proba(B)[:,1]
    ref=lr.predict_proba(A)[:,1];lex=percentile(skill_a,skill_b);lrpct=percentile(ref,result[MODELS[1]])
    result[MODELS[2]]=.25*lrpct+.75*lex
    if 'cosine' in cols:
        ca=extra_a.cosine.dropna();cbv=extra_b.cosine;semantic=lex.copy();known=cbv.notna().to_numpy()
        if len(ca):semantic[known]=percentile(ca,cbv.loc[known])
        result['Hybrid LR + lexical/LSA']=.25*lrpct+.75*(lex+semantic)/2
    return result

def run(data_dir,output,trees=120,scheme='all',no_stage=False,variants=None):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    raw,coh,_=load_cohort(data_dir);x=make_input(raw,'enriched');sal=salary_features(raw);docs=SkillDocuments(raw)
    inputs=None if no_stage else InterviewInputs(raw);variants=list(variants or VARIANTS)
    assert 'base' in variants and len(set(variants))==len(variants)
    d=raw[['year','y_offer']].join(sal);d['salary_raw_nonnull']=raw.job_salary.notna().astype(int)
    d.groupby('year').agg(n=('y_offer','size'),offers=('y_offer','sum'),raw_salary=('salary_raw_nonnull','sum'),valid_salary=('job_salary_given','sum'),fallback=('job_salary_fallback','sum'),candidate_llm=('cand_salary_known','sum')).reset_index().to_csv(out/'salary_coverage.csv',index=False)
    d.groupby(['year','job_salary_given']).y_offer.agg(['size','sum','mean']).reset_index().to_csv(out/'salary_by_outcome.csv',index=False)
    rows=[];overlaps=[];emb=[]
    folds={s:list(splits(raw,raw.index,s)) for s in ('candidate','job','joint')};common={k:folds['joint'][k][1] for k in range(3)}
    def save():
        metrics=pd.DataFrame(rows);metrics.to_csv(out/'metrics.csv',index=False);pd.DataFrame(emb).to_csv(out/'embedding_coverage.csv',index=False);pd.DataFrame(overlaps).to_csv(out/'overlap.csv',index=False)
        keys=['scheme','subset','variant','model'];cols=['ap','roc_auc','precision_at_10pct','recall_at_10pct','brier','logloss','candidate_auc','candidate_hit1','candidate_random_hit1','job_auc']
        metrics.groupby(keys).agg(folds=('fold','size'),test_n=('n','sum'),offers=('offers','sum'),candidate_mixed=('candidate_mixed','sum'),**{c:(c,'mean') for c in cols}).reset_index().to_csv(out/'summary.csv',index=False)
        base=metrics[metrics.variant.eq('base')][['scheme','fold','subset','model',*cols]]
        delta=metrics.merge(base,on=['scheme','fold','subset','model'],suffixes=('','_base'),validate='many_to_one')
        for c in cols:delta[c+'_delta']=delta[c]-delta[c+'_base']
        delta[['scheme','fold','subset','variant','model',*[c+'_delta' for c in cols]]].to_csv(out/'deltas.csv',index=False)
    def evaluate_fold(s,k,tr,te,oof=None,sp=None,paired=None):
        prep=make_preprocessor('enriched');A=prep.fit_transform(x.loc[tr]);B=prep.transform(x.loc[te]);
        if oof is not None:
            sc=StandardScaler().fit(logscore(oof.loc[tr]));A=np.column_stack([A,sc.transform(logscore(oof.loc[tr]))]);B=np.column_stack([B,sc.transform(logscore(sp.loc[te]))])
        ea,eb,info=docs.fold(tr,te);extra_a=sal.loc[tr].join(ea);extra_b=sal.loc[te].join(eb)
        emb.append(dict(scheme=s,fold=k,**info,train_known=int(ea.embedding_known.sum()),test_known=int(eb.embedding_known.sum()),train_n=len(tr),test_n=len(te)))
        overlaps.append(overlap(raw,tr,te,s,k));f=raw.loc[te,['candidate_id','job_id','year','y_offer']]
        masks={'all':np.ones(len(te),bool)}
        if paired is not None:masks['paired']=te.isin(paired)
        if s=='temporal':masks['new_both']=~f.candidate_id.isin(raw.loc[tr,'candidate_id']).to_numpy()&~f.job_id.isin(raw.loc[tr,'job_id']).to_numpy()
        skill_a=skill_coverage_scores(x.loc[tr]);skill_b=skill_coverage_scores(x.loc[te]);mu=raw.loc[tr,'y_offer'].mean()
        def add(variant,name,p):
            for sub,mask in masks.items():
                if not mask.any():continue
                ff=f.loc[mask];m=evaluate(ff.y_offer,p[mask],probabilistic=not name.startswith('Hybrid'));w=within(ff,p[mask],'candidate_id');j=within(ff,p[mask],'job_id')
                rows.append(dict(scheme=s,fold=k,subset=sub,variant=variant,model=name,train_n=len(tr),train_offers=int(raw.loc[tr,'y_offer'].sum()),**m,**{'candidate_'+key:val for key,val in w.items()},job_auc=j['auc']))
        add('base','Dummy',np.full(len(te),mu))
        for v in variants:
            for name,p in fit_variant(A,B,extra_a,extra_b,raw,tr,skill_a,skill_b,v).items():add(v,name,p)
        save();print(s,k,'done',len(tr),len(te),flush=True)
    for s in ('candidate','job','joint'):
        if scheme not in ('all','group',s):continue
        for k,(tr,te) in enumerate(folds[s]):
            oo,sp=(None,None) if no_stage else stage_oof(raw,inputs,tr,te,s,trees)
            evaluate_fold(s,k+1,tr,te,oo,sp,common[k])
    if scheme in ('all','temporal'):
        past=pd.Series(np.nan,index=raw.index)
        for year in range(2019,2025):
            tr,te=make_time_fold(raw,year);sp=None if no_stage else stage(inputs,raw,tr,te,trees)
            if year>=2021:
                ix=tr if no_stage else tr[past.loc[tr].notna()]
                evaluate_fold('temporal',year,ix,te,None if no_stage else past,sp)
            if not no_stage:past.loc[te]=sp
    manifest=dict(seed=SEED,trees=None if no_stage else trees,stage=not no_stage,scheme=scheme,variants=variants,features={v:list(VARIANTS[v]) for v in variants},horizon_days=90,salary_range=[15000,250000],embedding='TF-IDF min_df=5 + SVD32, fit train only, deduplicated entities',selection='fixed exploratory variants; reused folds, no nested selection or untouched test',cohort_n=len(raw),cohort_offers=int(raw.y_offer.sum()),python=platform.python_version(),sklearn=sklearn.__version__,catboost=catboost.__version__,pandas=pd.__version__,input_sha256={f:hashlib.sha256((Path(data_dir)/f).read_bytes()).hexdigest() for f in ('candidates.csv','jobs.csv','history.csv')})
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');return pd.DataFrame(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--trees',type=int,default=120);p.add_argument('--no-stage',action='store_true');p.add_argument('--scheme',choices=['all','group','candidate','job','joint','temporal'],default='all');p.add_argument('--variants',nargs='+',choices=list(VARIANTS));a=p.parse_args()
    if a.trees<1:p.error('--trees must be positive')
    with threadpool_limits(limits=THREADS):run(a.data_dir,a.output,a.trees,a.scheme,a.no_stage,a.variants)
