"""Контракт сервиса: оценка совпадения и явно экспериментальные прогнозы оффера.

Только исследовательское применение; обучение и чтение CSV не требуются.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from collections.abc import Mapping
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import expit, logit

BASE_DIR = Path(__file__).resolve().parent
NOTEBOOKS = BASE_DIR.parent / 'notebooks'
OFFER_CODE = NOTEBOOKS / 'offer' / 'code'
if str(OFFER_CODE) not in sys.path:
    sys.path.insert(0, str(OFFER_CODE))
from offer_features import PROFILE_FIELDS, EXTENDED_PROFILE_FIELDS, _labels
from offer_training import make_input

REQUIRED_FIELDS = tuple(dict.fromkeys((*PROFILE_FIELDS, *EXTENDED_PROFILE_FIELDS,
    'candidate_llm_years_of_work_experience', 'job_llm_required_years_of_work_experience',
    'candidate_llm_expertise_area', 'job_llm_expertise_area',
    'candidate_llm_job_category', 'job_llm_job_category')))
MULTI = ('skills', 'expertise_area', 'job_category', 'contract_type', 'llm_hard_skills',
         'llm_programming_languages', 'llm_tools_technologies', 'llm_soft_skills',
         'llm_industry_domains', 'llm_languages_spoken', 'llm_required_languages_spoken',
         'llm_expertise_area', 'llm_job_category')
ALIASES = {'category':'job_category', 'hard_skills':'llm_hard_skills',
           'soft_skills':'llm_soft_skills','programming_languages':'llm_programming_languages',
           'tools_technologies':'llm_tools_technologies','industry_domains':'llm_industry_domains',
           'seniority_level':'llm_seniority_level'}
CANDIDATE_ALIASES = {'highest_diploma':'llm_highest_diploma', 'management_experience':'llm_management_experience',
                     'languages':'llm_languages_spoken','languages_spoken':'llm_languages_spoken'}
JOB_ALIASES = {'required_years_experience':'llm_required_years_of_work_experience',
               'required_lowest_diploma':'llm_required_lowest_diploma','required_management_experience':'llm_required_management_experience',
               'languages':'llm_required_languages_spoken','required_languages_spoken':'llm_required_languages_spoken'}

def _profile(record, side):
    if not isinstance(record, Mapping):
        raise TypeError('Профиль должен быть словарём')
    allowed = {c[len(side)+1:] for c in REQUIRED_FIELDS if c.startswith(side+'_')}
    aliases = {**ALIASES, **(CANDIDATE_ALIASES if side=='candidate' else JOB_ALIASES)}
    out = {}
    # Каноническое имя имеет приоритет; префикс принимается для удобства.
    supplied = {str(k).removeprefix(side+'_'):v for k,v in record.items() if isinstance(k,str)}
    # При наличии обоих форматов канонический непрефиксный ключ имеет приоритет.
    supplied.update({k:v for k,v in record.items() if k in allowed})
    for key in allowed:
        v = supplied.get(key, None)
        if key not in supplied:
            v = next((supplied[a] for a,t in aliases.items() if t==key and a in supplied),None)
        if v is None or (pd.api.types.is_scalar(v) and pd.isna(v)) or (isinstance(v,str) and not v.strip()):
            v = np.nan
        elif key in MULTI:
            if isinstance(v,(list,tuple,set)):
                if any(t is not None and not isinstance(t,str) for t in v):
                    raise TypeError(f'{key}: элементы списка должны быть строками')
                v = ';'.join(sorted({t.strip() for t in v if t is not None and t.strip()})) or np.nan
            elif not isinstance(v,str):
                raise TypeError(f'{key}: ожидается строка или список')
            # CSV использует ;. Списки из интерфейса предпочтительнее строк с запятыми.
            elif ';' not in v and key in ('skills','llm_hard_skills','llm_soft_skills','llm_programming_languages','llm_tools_technologies'):
                v = ';'.join(t.strip() for t in v.split(',') if t.strip())
        elif key == 'years_experience' and isinstance(v,(int,float)):
            if isinstance(v,bool): raise ValueError('Некорректный опыт')
            if not np.isfinite(v) or v<0: raise ValueError('Некорректный опыт')
            v = '0-2 years' if v<3 else '3-6 years' if v<=6 else '+6 years'
        elif key == 'llm_seniority_level' and str(v).strip().lower()=='middle':
            v='mid'
        elif key in ('llm_years_of_work_experience','llm_required_years_of_work_experience') and isinstance(v,(int,float)):
            if isinstance(v,bool) or not np.isfinite(v) or v<0: raise ValueError('Некорректный опыт')
            if key == 'llm_years_of_work_experience': v=str(int(v))
        elif not pd.api.types.is_scalar(v):
            raise TypeError(f'{key}: ожидается скаляр')
        out[side+'_'+key]=v
    if not any(pd.notna(v) for v in out.values()):
        raise ValueError(f'Нет известных полей профиля {side}')
    return out

def build_profiles(candidate, vacancies):
    """Одна строка на вакансию; неизвестные поля игнорируются, пропуски не выдумываются."""
    c=_profile(candidate,'candidate')
    rows=[{**c,**_profile(v,'job')} for v in vacancies]
    return pd.DataFrame(rows,columns=REQUIRED_FIELDS)

def transform_features(features, spec):
    """Фиксированная предобработка, экспортированная из обученного sklearn Pipeline."""
    x=features.loc[:,spec['numeric']].to_numpy(dtype=float,na_value=np.nan)
    x=np.where(np.isnan(x),np.asarray(spec['fill']),x)
    x=(x-np.asarray(spec['mean']))/np.asarray(spec['scale'])
    cat=np.zeros((len(features),spec['category_width']),dtype=float)
    for column,mapping in spec['categories'].items():
        values=features[column].astype(object).where(features[column].notna(),spec['missing_category'])
        for i,v in enumerate(values):
            idx=mapping['known'].get(str(v),mapping['unknown'])
            if idx is not None: cat[i,idx]=1.
    a=np.concatenate([x,cat],axis=1)[:,spec['selected']]
    if not np.isfinite(a).all(): raise ValueError('Признаки содержат бесконечность')
    return a

class ResearchOfferPredictor:
    def __init__(self, model_dir=BASE_DIR):
        directory=Path(model_dir)
        self.metadata=json.loads((directory/'offer_model_metadata.json').read_text(encoding='utf-8'))
        self.spec=json.loads((directory/'offer_preprocessing.json').read_text(encoding='utf-8'))
        if self.metadata['schema_version']!=1 or self.metadata['model_version'] != MODEL_VERSION:
            raise ValueError('Неизвестная версия модели')
        for name,expected in self.metadata['feature_source_sha256'].items():
            actual=hashlib.sha256((OFFER_CODE/name).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
            if actual!=expected:
                raise ValueError(f'Изменился исходник признаков {name}; требуется совместимый экспорт модели')
        for name,expected in self.metadata['sha256'].items():
            if hashlib.sha256((directory/name).read_bytes()).hexdigest()!=expected:
                raise ValueError(f'Нарушена целостность {name}')
        self.model=CatBoostClassifier(); self.model.load_model(str(directory/'offer_model.cbm'))
    def predict_profiles(self, raw_profiles):
        """Точный CSV-контракт: DataFrame с candidate_/job_ полями, без этапов отбора."""
        if not raw_profiles.index.is_unique: raise ValueError('Индекс должен быть уникальным')
        if len(raw_profiles)==0:
            return pd.DataFrame(index=raw_profiles.index,columns=['offer_score','offer_probability'],dtype=float)
        profiles=raw_profiles.reindex(columns=REQUIRED_FIELDS)
        x=transform_features(make_input(profiles,'enriched'),self.spec)
        s=self.model.predict_proba(x,thread_count=3)[:,1]
        cal=self.metadata['calibration']
        p=expit(cal['intercept']+cal['slope']*logit(np.clip(s,1e-6,1-1e-6)))
        if not np.isfinite(s).all() or not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():
            raise RuntimeError('Некорректный прогноз')
        return pd.DataFrame({'offer_score':s,'offer_probability':p},index=raw_profiles.index)
    def predict_many(self,candidate,vacancies):
        """Порядок результатов совпадает с порядком вакансий; не сортирует список."""
        return self.predict_profiles(build_profiles(candidate,vacancies))
    def predict(self,candidate,vacancy):
        return float(self.predict_many(candidate,[vacancy]).iloc[0]['offer_probability'])

@lru_cache(maxsize=2)
def load_offer_model(model_dir=BASE_DIR):
    return ResearchOfferPredictor(model_dir)

# Стабильный контракт для интерфейса, независимо от версии ML-модели.
API_VERSION = 1
MODEL_VERSION = 'offer-catboost-legacy-2020-22-v1'
MATCH_GROUPS = ('skills', 'llm_hard_skills', 'llm_programming_languages',
                'llm_tools_technologies', 'llm_expertise_area', 'llm_job_category')
RESULT_COLUMNS = ('match_score', 'match_groups_known', 'offer_probability',
                  'research_offer_score', 'research_offer_probability',
                  'probability_validated', 'model_version', 'status')


def _match_scores(profiles):
    """Среднее покрытия требований по группам, где обе стороны известны.

    Это эвристика, НЕ вероятность. Пропущенная группа не считается нулём.
    Не используется для решений работодателя о кандидатах.
    """
    scores, counts = [], []
    for _, row in profiles.iterrows():
        coverages = []
        for group in MATCH_GROUPS:
            a, b = _labels(row['candidate_'+group]), _labels(row['job_'+group])
            if a and b:
                coverages.append(len(a & b) / len(b))
        scores.append(float(np.mean(coverages)) if coverages else None)
        counts.append(len(coverages))
    return scores, counts


def get_offer_status(model_dir=BASE_DIR):
    """Метаданные для отображения статуса модели; не загружает CatBoost."""
    metadata = json.loads((Path(model_dir)/'offer_model_metadata.json').read_text(encoding='utf-8'))
    return {key: metadata[key] for key in ('api_version', 'model_version',
            'probability_validated', 'quality_status', 'target', 'evaluation_summary',
            'limitations')}


def predict_offers(candidate, vacancies, *, research=False, model_dir=BASE_DIR):
    """Одна строка на вакансию в исходном порядке (индекс 0..n-1).

    По умолчанию ML-прогнозы не вычисляются. В исследовательском режиме
    возвращаются отдельно в research_offer_*, а offer_probability остаётся NA.
    Никаких автоматических решений, обучения или сортировки.
    """
    if not isinstance(research, bool):
        raise TypeError('research должен быть bool')
    if isinstance(vacancies, (Mapping, str, bytes)):
        raise TypeError('vacancies: последовательность словарей вакансий')
    profiles = build_profiles(candidate, vacancies)
    scores, counts = _match_scores(profiles)
    result = pd.DataFrame(index=profiles.index)
    result['match_score'] = pd.array(scores, dtype='Float64')
    result['match_groups_known'] = pd.array(counts, dtype='Int64')
    for col in ('offer_probability', 'research_offer_score', 'research_offer_probability'):
        result[col] = pd.array([None]*len(result), dtype='Float64')
    if research and len(result):
        estimates = load_offer_model(Path(model_dir).resolve()).predict_profiles(profiles)
        result['research_offer_score'] = pd.array(estimates.offer_score, dtype='Float64')
        result['research_offer_probability'] = pd.array(estimates.offer_probability, dtype='Float64')
    result['probability_validated'] = False
    result['model_version'] = MODEL_VERSION
    result['status'] = 'research_only' if research else 'offer_unavailable'
    return result.loc[:, RESULT_COLUMNS]


def predict_offer_probabilities(candidate, vacancies, *, research=False, model_dir=BASE_DIR):
    """Алиас пакетного API; результат включает статус и отдельные оценки."""
    return predict_offers(candidate, vacancies, research=research, model_dir=model_dir)


def predict_offer_probability(candidate, vacancy, *, research=False, model_dir=BASE_DIR):
    """None по умолчанию; с research=True — экспериментальная оценка, НЕ валидированная вероятность."""
    result = predict_offers(candidate, [vacancy], research=research, model_dir=model_dir)
    return float(result.iloc[0]['research_offer_probability']) if research else None
