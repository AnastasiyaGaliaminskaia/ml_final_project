"""Финальная оценка автономных моделей. Ранее раскрытые фолды, не независимый тест."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits
from offer_quality import load_cohort, make_time_fold, SEED, THREADS
from offer_entity_split import splits, percentile, within
from offer_training import make_input, make_preprocessor, evaluate, skill_coverage_scores
from offer_enrichment import salary_features, VARIANTS
CONFIGS={'CB base':('CB','base'),'CB salary':('CB','salary_actual'),'LR base':('LR','base'),'LR salary':('LR','salary_full')}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def z(p):return logit(np.clip(np.asarray(p),1e-6,1-1e-6)).reshape(-1,1)
def fit_cal(p,y):
    m=LogisticRegression(C=1.,max_iter=1000).fit(z(p),y)
    return {'intercept':float(m.intercept_[0]),'slope':float(m.coef_[0,0])}
def apply_cal(p,c):return expit(c['intercept']+c['slope']*z(p).ravel())
def extra_matrix(a,b,sal,tr,te,var):
    cols=list(VARIANTS[var]);extra=None
    if cols:
        imp=SimpleImputer(strategy='median',keep_empty_features=True);sc=StandardScaler()
        za=sc.fit_transform(imp.fit_transform(sal.loc[tr,cols]));zb=sc.transform(imp.transform(sal.loc[te,cols]))
        a=np.column_stack([a,za]);b=np.column_stack([b,zb]);extra={'columns':cols,'fill':imp.statistics_.tolist(),'mean':sc.mean_.tolist(),'scale':sc.scale_.tolist()}
    return a,b,extra
def estimator(fam):
    if fam=='LR':return LogisticRegression(C=.03,max_iter=1500,solver='lbfgs',random_state=SEED)
    return CatBoostClassifier(iterations=300,depth=4,learning_rate=.04,l2_leaf_reg=40,loss_function='Logloss',verbose=False,random_seed=SEED,thread_count=THREADS,allow_writing_files=False)
def fit_one(raw,x,sal,tr,te,name):
    fam,var=CONFIGS[name];prep=make_preprocessor('enriched');a,b,extra=extra_matrix(prep.fit_transform(x.loc[tr]),prep.transform(x.loc[te]),sal,tr,te,var)
    m=estimator(fam).fit(a,raw.loc[tr,'y_offer']);return m.predict_proba(b)[:,1],m,prep,extra,a

def fold_list(raw):
    fs={s:list(splits(raw,raw.index,s)) for s in ('candidate','job','joint')}
    for s,folds in fs.items():
        for k,(tr,te) in enumerate(folds):yield s,k+1,tr,te,fs['joint'][k][1]
    for y in range(2021,2025):
        tr,te=make_time_fold(raw,y);yield 'temporal',y,tr,te,None

def metrics(f,p,prob=True):
    m=evaluate(f.y_offer,p,probabilistic=prob);m.update({'candidate_'+k:v for k,v in within(f,p,'candidate_id').items()});m['job_auc']=within(f,p,'job_id')['auc'];m['mean_score']=float(np.mean(p));return m

def summarize(m,path):
    keys=['scheme','subset','model'];cols=['rate','ap','roc_auc','brier','logloss','precision_at_10pct','recall_at_10pct','lift_at_10pct','candidate_auc','candidate_hit1','candidate_random_hit1','job_auc','mean_score']
    m.groupby(keys).agg(folds=('fold','size'),test_n=('n','sum'),offers=('offers','sum'),candidate_mixed=('candidate_mixed','sum'),**{c:(c,'mean') for c in cols}).reset_index().to_csv(path,index=False)

def run_compare(raw,x,sal,out,scratch):
    rows=[];preds=[]
    for s,k,tr,te,paired in fold_list(raw):
        f=raw.loc[te,['candidate_id','job_id','year','y_offer']].copy();f['scheme']=s;f['fold']=k;f['paired']=te.isin(paired) if paired is not None else False;f['Dummy']=raw.loc[tr,'y_offer'].mean()
        prep=make_preprocessor('enriched');a=prep.fit_transform(x.loc[tr]);b=prep.transform(x.loc[te]);y=raw.loc[tr,'y_offer']
        for name,(fam,var) in CONFIGS.items():
            A,B,_=extra_matrix(a,b,sal,tr,te,var);m=estimator(fam).fit(A,y);f[name]=m.predict_proba(B)[:,1]
            if name=='LR base':f['Hybrid LR']=.25*percentile(m.predict_proba(A)[:,1],f[name])+.75*percentile(skill_coverage_scores(x.loc[tr]),skill_coverage_scores(x.loc[te]))
        masks={'all':np.ones(len(te),bool)}
        if paired is not None:masks['paired']=f.paired.to_numpy()
        if s=='temporal':masks['new_both']=~f.candidate_id.isin(raw.loc[tr,'candidate_id']).to_numpy()&~f.job_id.isin(raw.loc[tr,'job_id']).to_numpy()
        for name in ['Dummy',*CONFIGS,'Hybrid LR']:
            for sub,mask in masks.items():
                if mask.any():rows.append(dict(scheme=s,fold=k,subset=sub,model=name,train_n=len(tr),train_offers=int(y.sum()),**metrics(f.loc[mask],f.loc[mask,name],name!='Hybrid LR')))
        preds.append(f);pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False);pd.concat(preds).to_csv(scratch/'predictions.csv',index=True);print('compare',s,k,flush=True)
    summarize(pd.DataFrame(rows),out/'summary.csv')

def inner_scores(raw,x,sal,tr,scheme,name):
    o=pd.Series(np.nan,index=tr)
    if scheme=='temporal':
        for year in sorted(raw.loc[tr,'year'].unique())[1:]:
            a=tr[raw.loc[tr,'year'].lt(year).to_numpy()];b=tr[raw.loc[tr,'year'].eq(year).to_numpy()]
            if raw.loc[a,'y_offer'].nunique()==2:o.loc[b]=fit_one(raw,x,sal,a,b,name)[0]
    else:
        for a,b in splits(raw,tr,scheme,n=2,seed=SEED+7,all_cross=scheme=='joint'):
            assert o.loc[b].isna().all();o.loc[b]=fit_one(raw,x,sal,a,b,name)[0]
        assert o.notna().all()
    return o.dropna()

def run_cal(raw,x,sal,out,scratch,name):
    preds=pd.read_csv(scratch/'predictions.csv',index_col=0,dtype={'application_id':'string','candidate_id':'string','job_id':'string'});rows=[];parameters=[];bins=[]
    for s,k,tr,te,paired in fold_list(raw):
        f=preds[(preds.scheme==s)&(preds.fold==k)].loc[te].copy();o=inner_scores(raw,x,sal,tr,s,name)
        assert set(o.index)<=set(tr) and not set(o.index)&set(te)
        c=fit_cal(o,raw.loc[o.index,'y_offer']);p=f[name].to_numpy();q=apply_cal(p,c)
        parameters.append(dict(scheme=s,fold=k,n_cal=len(o),offers_cal=int(raw.loc[o.index,'y_offer'].sum()),**c))
        masks={'all':np.ones(len(te),bool)}
        if paired is not None:masks['paired']=f.paired.to_numpy()
        for method,scores in [('raw',p),('sigmoid',q),('prior',f.Dummy.to_numpy())]:
            for sub,mask in masks.items():
                t=f.loc[mask];v=scores[mask];rows.append(dict(scheme=s,fold=k,subset=sub,model=method,**metrics(t,v)))
                groups=np.digitize(v,[.005,.01,.02,.05,.1,.2])
                for i in np.unique(groups):
                    ix=groups==i;bins.append(dict(scheme=s,fold=k,subset=sub,method=method,bin=int(i),n=int(ix.sum()),offers=int(t.y_offer.iloc[ix].sum()),mean_pred=float(v[ix].mean()),observed=float(t.y_offer.iloc[ix].mean())))
        pd.DataFrame(rows).to_csv(out/'calibration_metrics.csv',index=False);pd.DataFrame(parameters).to_csv(out/'calibration_parameters.csv',index=False);pd.DataFrame(bins).to_csv(out/'calibration_bins.csv',index=False);print('cal',s,k,flush=True)
    summarize(pd.DataFrame(rows),out/'calibration_summary.csv')

def weighted_ranker(y,score):
    """AP и ROC-AUC с весами и корректным учётом равных баллов; сортируем один раз."""
    order=np.argsort(-np.asarray(score),kind='stable');v=np.asarray(score)[order];yy=np.asarray(y,dtype=float)[order]
    starts=np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1]
    def evaluate_weights(w):
        ww=np.asarray(w,dtype=float)[order];pos=np.add.reduceat(ww*yy,starts);neg=np.add.reduceat(ww*(1-yy),starts)
        p,n=pos.sum(),neg.sum()
        if p==0 or n==0:return None
        cp,cn=np.cumsum(pos),np.cumsum(neg);den=cp+cn
        precision=np.divide(cp,den,out=np.zeros_like(cp),where=den>0)
        return np.array([np.sum(pos*precision)/p,np.sum(pos*(n-cn+.5*neg))/(p*n)])
    return evaluate_weights

def bootstrap(out,scratch,name,repeat=300):
    """Парные дельты; отдельная кластеризация по кандидатам и вакансиям. Условно на фиксированных прогнозах."""
    p=pd.read_csv(scratch/'predictions.csv',index_col=0,dtype={'application_id':'string','candidate_id':'string','job_id':'string'});rng=np.random.default_rng(SEED);rows=[];reference='CB base' if name!='CB base' else 'LR base'
    for s,sub in [('candidate','all'),('candidate','paired'),('job','paired'),('joint','paired'),('temporal','all')]:
        t=p[p.scheme.eq(s)].copy();t=t[t.paired] if sub=='paired' else t
        for yr in ([None,2024] if s=='temporal' else [None]):
            zz=t[t.fold.eq(yr)] if yr else t[t.fold.le(2023)] if s=='temporal' else t
            for cluster in ['candidate_id','job_id']:
                codes,_=pd.factorize(zz[cluster]);n=int(codes.max()+1);y=zz.y_offer.to_numpy();a=zz[name].to_numpy();b=zz[reference].to_numpy();f=zz.fold.to_numpy();masks=[f==k for k in sorted(set(f))]
                rankers=[(weighted_ranker(y[m],a[m]),weighted_ranker(y[m],b[m])) for m in masks]
                def delta(w):
                    vals=[]
                    for mask,(ra,rb) in zip(masks,rankers):
                        va,vb=ra(w[mask]),rb(w[mask])
                        if va is None or vb is None:return None
                        vals.append(va-vb)
                    return np.mean(vals,axis=0)
                point=delta(np.ones(len(zz)));samples=[]
                for _ in range(repeat):
                    w=np.bincount(rng.integers(n,size=n),minlength=n)[codes];v=delta(w)
                    if v is not None:samples.append(v)
                ci=np.quantile(samples,[.025,.975],axis=0)
                for i,metric in enumerate(['ap','roc_auc']):rows.append(dict(scheme=s,subset=sub,period='2024' if yr else '2021-2023' if s=='temporal' else 'all',cluster=cluster,model=name,reference=reference,metric=metric,delta=point[i],low=ci[0,i],high=ci[1,i],repeats=len(samples)))
    pd.DataFrame(rows).to_csv(out/('bootstrap_salary.csv' if name=='CB salary' else 'bootstrap.csv'),index=False)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--scratch',type=Path,required=True);p.add_argument('--phase',choices=['compare','calibrate','bootstrap','export'],required=True);p.add_argument('--selected',choices=list(CONFIGS),default='CB base');p.add_argument('--model-dir',type=Path);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True);args.scratch.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=THREADS):
        if args.phase=='bootstrap':bootstrap(args.output,args.scratch,args.selected);return
        raw,_,_=load_cohort(args.data_dir);x=make_input(raw,'enriched');sal=salary_features(raw)
        if args.phase=='compare':run_compare(raw,x,sal,args.output,args.scratch)
        elif args.phase=='calibrate':run_cal(raw,x,sal,args.output,args.scratch,args.selected)
        else:
            if args.model_dir is None:p.error('--model-dir required')
            from offer_final_export import export
            export(raw,x,sal,args)
if __name__=='__main__':main()
