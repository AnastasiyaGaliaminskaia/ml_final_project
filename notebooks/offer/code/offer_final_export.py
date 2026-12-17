"""Экспорт автономной модели: CBM + JSON, без pickle и без чтения CSV при прогнозе."""
from __future__ import annotations
import platform
import hashlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, catboost
from offer_finalization import CONFIGS, sha, dump, fit_one, fit_cal, apply_cal
from offer_training import make_input


def export_spec(prep, extra):
    enc=prep.named_steps['encode'];num=enc.named_transformers_['num'];cat=enc.named_transformers_['cat'];ohe=cat.named_steps['onehot']
    nums=list(enc.transformers_[0][2]);cats=list(enc.transformers_[1][2]);mapping={};offset=0
    for col,levels,rare in zip(cats,ohe.categories_,ohe.infrequent_categories_):
        rare=set() if rare is None else set(rare);frequent=[v for v in levels if v not in rare]
        unknown=offset+len(frequent) if rare else None
        known={str(v):offset+i for i,v in enumerate(frequent)};known.update({str(v):unknown for v in rare})
        mapping[col]={'known':known,'unknown':unknown};offset+=len(frequent)+bool(rare)
    selected=np.flatnonzero(prep.named_steps['drop_train_constant'].get_support()).tolist()
    return {'numeric':nums,'fill':num.named_steps['impute'].statistics_.tolist(),'mean':num.named_steps['scale'].mean_.tolist(),'scale':num.named_steps['scale'].scale_.tolist(),'missing_category':'__missing__','categories':mapping,'category_width':int(offset),'selected':selected,'feature_names':prep.get_feature_names_out().tolist()+(extra['columns'] if extra else []),'salary':extra}


def export(raw,x,sal,args):
    assert args.selected=='CB base', 'Экспорт зафиксирован для выбранной автономной конфигурации CB base'
    root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root))
    from prediction.offer_pred import REQUIRED_FIELDS, transform_features, MODEL_VERSION, ResearchOfferPredictor
    out=args.output;directory=args.model_dir;directory.mkdir(parents=True,exist_ok=True)
    # OOF по кандидатам для калибратора окончательного артефакта, не новая оценка качества.
    f=pd.read_csv(args.scratch/'predictions.csv',index_col=0,dtype={'application_id':'string','candidate_id':'string','job_id':'string'});f=f[f.scheme.eq('candidate')].loc[raw.index]
    assert f.index.is_unique and np.array_equal(f.y_offer,raw.y_offer)
    c=fit_cal(f[args.selected],f.y_offer)
    score,m,prep,extra,A=fit_one(raw,x,sal,raw.index,raw.index,args.selected)
    spec=export_spec(prep,extra);dump(directory/'offer_preprocessing.json',spec)
    assert extra is None
    B=transform_features(x,spec)
    np.testing.assert_allclose(A,B,atol=1e-10,rtol=1e-10)
    m.save_model(str(directory/'offer_model.cbm'))
    # Глобальная importance — распределение влияния на прогноз, не причинность.
    imp=pd.DataFrame({'feature':spec['feature_names'],'importance':m.get_feature_importance()}).sort_values('importance',ascending=False)
    imp.to_csv(out/'importance.csv',index=False)
    s=pd.read_csv(out/'calibration_metrics.csv');summary=pd.read_csv(out/'calibration_summary.csv')
    def record(frame):
        r=frame.iloc[0];return {k:float(r[k]) for k in ['ap','rate','roc_auc','brier','logloss','precision_at_10pct','recall_at_10pct','candidate_auc','candidate_hit1'] if pd.notna(r[k])}
    evaluation={}
    for scheme,subset in [('candidate','all'),('job','paired'),('joint','paired')]:
        evaluation[scheme]=record(summary[(summary.scheme==scheme)&(summary.subset==subset)&(summary.model=='sigmoid')])
    for year in range(2021,2025):
        for method,label in [('sigmoid',f'temporal_{year}'),('prior',f'baseline_{year}')]:
            evaluation[label]=record(s[(s.scheme=='temporal')&(s.fold==year)&(s.subset=='all')&(s.model==method)])
    code=Path(__file__).resolve().parent
    md={'schema_version':2,'api_version':1,'model_version':MODEL_VERSION,'probability_validated':False,'quality_status':'research_only_temporal_generalization_not_confirmed','target':'recorded_offer_within_90_days','horizon_days':90,'configuration':args.selected,'stage_used':False,'feature_set':'enriched','salary_used':False,'lsa_used':False,'training_years':list(range(2018,2025)),'train_n':len(raw),'train_offers':int(raw.y_offer.sum()),'calibration_n':len(f),'calibration_offers':int(f.y_offer.sum()),'calibration':c,'calibration_method':'sigmoid on candidate-grouped OOF; final refit on all mature histories','required_profile_fields':list(REQUIRED_FIELDS),'encoded_features':A.shape[1],'params':{'depth':4,'iterations':300,'learning_rate':.04,'l2_leaf_reg':40},'evaluation_summary':evaluation,'evaluation_note':'Переиспользованные исследовательские фолды; оценка калибровки внутри каждого train; не независимый тест. Финальный refit не оценивался на новой выборке.','limitations':['Нет записи об оффере ≠ отказ.','Статические профили без исторических снимков.','Временной сдвиг, неполнота регистрации и повторяющиеся вакансии.','Зарплатные признаки и LSA исследованы, но не используются в выбранном автономном артефакте.','Только исследовательское ранжирование, не решения о найме и не вероятностные веса зарплаты.'],'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'catboost':catboost.__version__},'data_sha256':{k:sha(args.data_dir/k) for k in ['candidates.csv','jobs.csv','history.csv']},'feature_source_sha256':{k:hashlib.sha256((code/k).read_text(encoding='utf-8').encode('utf-8')).hexdigest() for k in ['offer_features.py','offer_training.py']},'sha256':{k:sha(directory/k) for k in ['offer_model.cbm','offer_preprocessing.json']}}
    dump(directory/'offer_model_metadata.json',md)
    actual=ResearchOfferPredictor(directory).predict_profiles(raw)
    np.testing.assert_allclose(actual.offer_score,score,rtol=1e-10,atol=1e-12);np.testing.assert_allclose(actual.offer_probability,apply_cal(score,c),rtol=1e-10,atol=1e-12)
    dump(out/'manifest.json',{'selected':args.selected,'cohort_n':len(raw),'offers':int(raw.y_offer.sum()),'horizon_days':90,'seed':262,'stage_used':False,'salary_used':False,'lsa_used':False,'outer_folds':13,'calibration':'inner OOF within train (2-fold by relevant entities, all 2x2 blocks for joint; expanding earlier years for temporal)','bootstrap':'300 replicates per comparison; separate clustering by candidate and job; conditional on fixed predictions, no multiplicity correction','training_years':md['training_years'],'data_sha256':md['data_sha256'],'artifact_sha256':md['sha256'],'versions':md['versions'],'export_rows_checked':len(raw),'export_max_abs_error':float(np.max(np.abs(actual.offer_score-score)))})
    print('export parity',len(raw),float(np.max(np.abs(actual.offer_score-score))),flush=True)
