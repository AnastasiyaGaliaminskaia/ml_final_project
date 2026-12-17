"""Ретроспективная проверка cold-start по кандидатам и вакансиям."""
from __future__ import annotations
import argparse, hashlib, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, catboost
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits
from offer_quality import load_cohort, InterviewInputs, stage, logscore, SEED, THREADS
from offer_training import make_input, make_preprocessor, evaluate, skill_coverage_scores

CONFIGS = {'CatBoost L2=40':40, 'LogReg C=.03':None}
WEIGHT = .75


def fold_ids(raw, index, col, n, seed):
    p=raw.loc[index]; result=pd.Series(-1,index=index,dtype=int)
    for k,(_,b) in enumerate(StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=seed).split(p,p.y_offer,p[col])):
        result.iloc[b]=k
    assert (result>=0).all() and result.groupby(p[col]).nunique().max()==1
    return result


def splits(raw,index,scheme,n=3,seed=SEED,all_cross=False):
    """Joint: train вне обоих блоков, test в пересечении; остальное исключено."""
    c=fold_ids(raw,index,'candidate_id',n,seed)
    j=fold_ids(raw,index,'job_id',n,seed+19)
    if scheme=='candidate': masks=[(c.ne(k),c.eq(k)) for k in range(n)]
    elif scheme=='job': masks=[(j.ne(k),j.eq(k)) for k in range(n)]
    elif scheme=='joint':
        pairs=[(a,b) for a in range(n) for b in range(n)] if all_cross else [(k,k) for k in range(n)]
        masks=[(c.ne(a)&j.ne(b),c.eq(a)&j.eq(b)) for a,b in pairs]
    else: raise ValueError(scheme)
    for a,b in masks:
        tr,te=index[a.to_numpy()],index[b.to_numpy()]
        if not len(te) and all_cross: continue
        assert len(tr) and len(te) and not set(tr)&set(te)
        for col in ('candidate_id','job_id'):
            if scheme=='joint' or col==scheme+'_id':
                assert not set(raw.loc[tr,col])&set(raw.loc[te,col]),(scheme,col)
        assert raw.loc[tr,'y_offer'].nunique()==2 and raw.loc[tr,'y_reach'].nunique()==2
        yield tr,te


def stage_oof(raw,inputs,tr,te,scheme,trees):
    oof=pd.Series(np.nan,index=tr)
    for a,b in splits(raw,tr,scheme,n=2 if scheme=='joint' else 3,seed=SEED+1,all_cross=scheme=='joint'):
        assert oof.loc[b].isna().all()
        oof.loc[b]=stage(inputs,raw,a,b,trees)
    assert oof.notna().all()
    return oof,stage(inputs,raw,tr,te,trees)


def percentile(reference,scores):
    """Середина эмпирического процентиля; reference только из train."""
    r=np.sort(np.asarray(reference,float));s=np.asarray(scores,float)
    return (np.searchsorted(r,s,side='left')+np.searchsorted(r,s,side='right'))/(2*len(r))


def fit_scores(raw,x,tr,te,oof=None,sp=None):
    prep=make_preprocessor('enriched');A,B=prep.fit_transform(x.loc[tr]),prep.transform(x.loc[te])
    if oof is not None:
        sc=StandardScaler().fit(logscore(oof.loc[tr]))
        A=np.column_stack([A,sc.transform(logscore(oof.loc[tr]))]);B=np.column_stack([B,sc.transform(logscore(sp.loc[te]))])
    y=raw.loc[tr,'y_offer'].to_numpy(); pred={}
    for name,l2 in CONFIGS.items():
        m=LogisticRegression(C=.03,max_iter=1500,solver='lbfgs',random_state=SEED) if l2 is None else CatBoostClassifier(iterations=300,depth=4,learning_rate=.04,l2_leaf_reg=l2,loss_function='Logloss',verbose=False,random_seed=SEED,thread_count=THREADS,allow_writing_files=False)
        m.fit(A,y);pred[name]=m.predict_proba(B)[:,1]
        if l2 is None: lr_reference=m.predict_proba(A)[:,1]
    pred['Hybrid LR + 75% skills']=(1-WEIGHT)*percentile(lr_reference,pred['LogReg C=.03'])+WEIGHT*percentile(skill_coverage_scores(x.loc[tr]),skill_coverage_scores(x.loc[te]))
    return pred


def entity_prior(raw,tr,te,col,alpha=10.):
    """Диагностический baseline, не признак ML. Новый ID: частота train."""
    mu=raw.loc[tr,'y_offer'].mean();a=raw.loc[tr].groupby(col).y_offer.agg(['sum','size'])
    rates=(a['sum']+alpha*mu)/(a['size']+alpha)
    return raw.loc[te,col].map(rates).fillna(mu).to_numpy(float)


def within(frame,score,col):
    """Macro-AUC и ожидаемый Hit@1 при равных баллах, mixed-label ID."""
    z=frame[[col,'y_offer']].copy();z['score']=np.asarray(score)
    a=z.groupby(col).y_offer.agg(['size','sum']);a=a[(a['sum']>0)&(a['sum']<a['size'])]
    z=z[z[col].isin(a.index)].copy()
    if z.empty:return dict(mixed=0,auc=np.nan,hit1=np.nan,random_hit1=np.nan)
    ranks=z.groupby(col).score.rank(method='average');pos=(ranks*z.y_offer).groupby(z[col]).sum();p=a['sum'];n=a['size']-p
    top=z[z.score.eq(z.groupby(col).score.transform('max'))]
    return dict(mixed=len(a),auc=float(((pos-p*(p+1)/2)/(p*n)).mean()),hit1=float(top.groupby(col).y_offer.mean().mean()),random_hit1=float((p/a['size']).mean()))


def overlap(raw,tr,te,scheme,fold):
    a,b=raw.loc[tr],raw.loc[te]
    row=dict(scheme=scheme,fold=fold,train_n=len(a),train_offers=int(a.y_offer.sum()),test_n=len(b),test_offers=int(b.y_offer.sum()),excluded_n=len(raw)-len(a)-len(b))
    for col in ('candidate_id','job_id'):
        seen=b[col].isin(a[col]);prefix=col.replace('_id','')
        row.update({prefix+'_overlap_ids':int(b.loc[seen,col].nunique()),prefix+'_test_ids':int(b[col].nunique()),prefix+'_seen_rows':int(seen.sum()),prefix+'_seen_offers':int(b.loc[seen,'y_offer'].sum())})
    return row


def run(data_dir,output,trees=120,no_stage=False):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    raw,coh,exc=load_cohort(data_dir);x=make_input(raw,'enriched')
    assert not {'candidate_id','job_id','application_id','y_offer','y_reach'}&set(x.columns)
    inputs=None if no_stage else InterviewInputs(raw);coh.to_csv(out/'cohorts.csv',index=False)
    folds={s:list(splits(raw,raw.index,s)) for s in ('candidate','job','joint')}
    common={k:folds['joint'][k][1] for k in range(3)}
    rows=[];overlaps=[]
    def save():
        pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False);pd.DataFrame(overlaps).to_csv(out/'overlap.csv',index=False)
    def add(f,scheme,fold,subset,version,name,score,tr):
        if f.empty:return
        prob=name!='Skill rule' and not name.startswith('Hybrid')
        m=evaluate(f.y_offer,score,probabilistic=prob);c=within(f,score,'candidate_id');j=within(f,score,'job_id')
        rows.append(dict(scheme=scheme,fold=fold,subset=subset,version=version,model=name,train_n=len(tr),train_offers=int(raw.loc[tr,'y_offer'].sum()),**m,ap_lift=m['ap']/m['rate'] if m['rate'] else np.nan,**{'candidate_'+k:v for k,v in c.items()},**{'job_'+k:v for k,v in j.items()}))
    for scheme in ('candidate','job','joint'):
        for k,(tr,te) in enumerate(folds[scheme]):
            paired=common[k];assert set(paired)<=set(te)
            f=raw.loc[te,['candidate_id','job_id','year','y_offer']].copy()
            masks={'all':np.ones(len(te),bool),'paired':te.isin(paired)}
            if scheme=='candidate':
                seen=f.job_id.isin(raw.loc[tr,'job_id']).to_numpy();masks.update(seen_job=seen,new_job=~seen)
            overlaps.append(overlap(raw,tr,te,scheme,k+1))
            base={'Dummy':np.full(len(te),raw.loc[tr,'y_offer'].mean()),'Skill rule':skill_coverage_scores(x.loc[te]),'Job prior raw':entity_prior(raw,tr,te,'job_id',0),'Job prior smoothed':entity_prior(raw,tr,te,'job_id'),'Candidate prior smoothed':entity_prior(raw,tr,te,'candidate_id')}
            versions={'baseline':base,'without_stage':fit_scores(raw,x,tr,te)}
            if inputs is not None:
                oof,sp=stage_oof(raw,inputs,tr,te,scheme,trees);versions['with_stage']=fit_scores(raw,x,tr,te,oof,sp)
            for version,pred in versions.items():
                for name,p in pred.items():
                    for subset,mask in masks.items():add(f.loc[mask],scheme,k+1,subset,version,name,p[mask],tr)
            save();print(scheme,k+1,'done',len(tr),len(te),int(f.y_offer.sum()),flush=True)
    metrics=pd.DataFrame(rows);keys=['scheme','subset','version','model']
    cols=['ap','roc_auc','ap_lift','precision_at_10pct','recall_at_10pct','brier','logloss','candidate_auc','candidate_hit1','candidate_random_hit1','job_auc']
    summary=metrics.groupby(keys,dropna=False).agg(folds=('fold','size'),test_n=('n','sum'),offers=('offers','sum'),candidate_mixed=('candidate_mixed','sum'),job_mixed=('job_mixed','sum'),**{c:(c,'mean') for c in cols}).reset_index();summary.to_csv(out/'summary.csv',index=False)
    pair=metrics[metrics.subset.eq('paired')].pivot(index=['fold','version','model'],columns='scheme',values=['ap','roc_auc','candidate_auc','job_auc']);deltas=pd.DataFrame(index=pair.index)
    for m in ['ap','roc_auc','candidate_auc','job_auc']:
        for s in ['job','joint']:deltas[m+'_'+s+'_minus_candidate']=pair[m][s]-pair[m]['candidate']
    deltas.reset_index().to_csv(out/'paired_deltas.csv',index=False)
    manifest={'seed':SEED,'trees':None if no_stage else trees,'stage':not no_stage,'horizon_days':90,'cohort_n':len(raw),'cohort_offers':int(raw.y_offer.sum()),'outer_folds':3,'joint_test_coverage':sum(len(v) for v in common.values())/len(raw),'joint_inner':'2x2 all cross blocks','candidate_job_inner':'3 group folds','hybrid_weight':WEIGHT,'hybrid_reference':'in-sample train predictions and train skill scores, not calibrated','python':platform.python_version(),'sklearn':sklearn.__version__,'catboost':catboost.__version__,'pandas':pd.__version__,'input_sha256':{f:hashlib.sha256((Path(data_dir)/f).read_bytes()).hexdigest() for f in ('candidates.csv','jobs.csv','history.csv')}}
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--trees',type=int,default=120);p.add_argument('--no-stage',action='store_true');a=p.parse_args()
    if a.trees<1:p.error('--trees must be positive')
    with threadpool_limits(limits=THREADS):run(a.data_dir,a.output,a.trees,a.no_stage)
