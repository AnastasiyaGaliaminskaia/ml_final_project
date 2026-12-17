"""Быстрая проверка интеграции: синтетические данные, без обучения и CSV."""
from pathlib import Path
import json
import tempfile
import shutil

import numpy as np
import pandas as pd

from prediction.offer_pred import (
    BASE_DIR, RESULT_COLUMNS, get_offer_status, load_offer_model,
    predict_offers, predict_offer_probability, predict_offer_probabilities,
    ResearchOfferPredictor,
)


def run_checks():
    candidate = {'skills': ['python', 'sql'], 'hard_skills': ['data analysis'],
                 'seniority_level': 'middle', 'llm_years_of_work_experience': 4}
    vacancies = [
        {'skills': ['sql'], 'hard_skills': ['data analysis'], 'required_years_experience': 3},
        {'skills': ['java'], 'hard_skills': ['web development']},
        {'category': 'unseen category'},
    ]
    load_offer_model.cache_clear()
    normal = predict_offers(candidate, vacancies)
    assert tuple(normal.columns) == RESULT_COLUMNS
    assert normal.index.tolist() == [0, 1, 2]
    assert normal['match_score'].iloc[:2].tolist() == [1., 0.]
    assert pd.isna(normal['match_score'].iloc[2])
    assert normal['match_groups_known'].tolist() == [2, 2, 0]
    assert normal['offer_probability'].isna().all()
    assert normal['research_offer_probability'].isna().all()
    assert not normal['probability_validated'].any()
    assert load_offer_model.cache_info().misses == 0
    assert predict_offer_probability(candidate, vacancies[0]) is None
    # JSON-контракт: pandas NA становится null, а не 0 или строкой.
    assert json.loads(normal.to_json(orient='records'))[2]['match_score'] is None
    assert predict_offers(candidate, []).empty
    assert predict_offers(candidate, [], research=True).empty
    assert load_offer_model.cache_info().misses == 0

    research = predict_offer_probabilities(candidate, vacancies, research=True)
    assert research['offer_probability'].isna().all()
    assert not research['probability_validated'].any()
    assert research['status'].eq('research_only').all()
    for key in ('research_offer_score', 'research_offer_probability'):
        assert research[key].notna().all() and research[key].between(0, 1).all()
    np.testing.assert_allclose(
        research['research_offer_probability'].to_numpy(dtype=float),
        [predict_offer_probability(candidate, v, research=True) for v in vacancies],
        atol=1e-12, rtol=1e-10)
    assert load_offer_model.cache_info().misses == 1
    pd.testing.assert_frame_equal(research, predict_offers(candidate, vacancies, research=True))
    # Алиасы, списки и строки; дополнительные данные исходов не влияют.
    alias = {'candidate_skills': 'python;sql', 'llm_hard_skills': 'data analysis',
             'llm_seniority_level': 'mid', 'llm_years_of_work_experience': 4,
             'target_offer': 1, 'candidate_id': 'synthetic', 'llm_sex': 'ignored'}
    pd.testing.assert_frame_equal(research, predict_offers(alias, vacancies, research=True))
    pd.testing.assert_frame_equal(research, predict_offers(candidate,
        [dict(v, job_offer_proposed_date='2024-01-01', job_id='synthetic') for v in vacancies],
        research=True))
    # Входные ошибки не должны подменяться нулевой вероятностью.
    for c, v in [({}, vacancies), (candidate, [{}]), (candidate, {'skills': ['sql']}),
                 ({'skills': [{'invalid': 1}]}, vacancies), ({'years_experience': -1}, vacancies)]:
        try:
            predict_offers(c, v)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError('Некорректный ввод не отклонён')
    status = get_offer_status()
    assert status['api_version'] == 1 and status['probability_validated'] is False
    assert status['model_version'] == 'offer-catboost-90d-research-v2'
    assert status['target'] == 'recorded_offer_within_90_days'
    assert 'temporal_2024' in status['evaluation_summary']
    # Зарплата, прогнозы этапов и фактические исходы не входят в выбранный артефакт.
    pd.testing.assert_frame_equal(research, predict_offers(dict(candidate, actual_salary=50000, interview_probability=.9),
        [dict(v, salary=100000, research_offer_score=.99) for v in vacancies], research=True))
    # Проверка обнаружения повреждения файла, не меняет оригинальный артефакт.
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for name in ('offer_model.cbm', 'offer_preprocessing.json', 'offer_model_metadata.json'):
            shutil.copyfile(BASE_DIR/name, directory/name)
        with (directory/'offer_model.cbm').open('ab') as stream:
            stream.write(b'corrupted')
        try:
            ResearchOfferPredictor(directory)
        except ValueError as exc:
            assert 'целостность' in str(exc)
        else:
            raise AssertionError('Повреждение артефакта не обнаружено')
    return normal, research


if __name__ == '__main__':
    normal, research = run_checks()
    print('OK: контракт, пропуски, пакетные и одиночные прогнозы, алиасы, JSON, кэш, целостность.')
    print(normal.to_string(index=False))
    print(research.to_string(index=False))
