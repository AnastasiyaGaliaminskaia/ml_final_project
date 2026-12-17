# Модель прогнозирования оффера — исследовательская часть

Здесь собраны материалы по второй части проекта. Интеграционный интерфейс и
замороженные артефакты остаются в `prediction/` — см. [инструкцию для сервиса](../../prediction/OFFER_README.md).

## Последовательность исследования

1. [Анализ данных и целевая переменная](offer_audit.ipynb)
2. [Подготовка выборки и временное разбиение](offer_split.ipynb)
3. [Разработка признаков](offer_features.ipynb)
4. [Обучение, оптимизация и оценка моделей](offer_training.ipynb)
5. [Ансамбли и сравнение архитектур](offer_ensembles.ipynb)
6. [Совершенствование признаков, методики оценки и калибровки](offer_refinement.ipynb)
7. [Контракт командной интеграции](offer_integration.ipynb)
8. [Дополнительная оценка качества и устойчивости](offer_quality.ipynb)
9. [Проверка новых вакансий и кандидатов](offer_entity_split.ipynb)
10. [Обогащение зарплатными признаками и LSA-навыками](offer_enrichment.ipynb)

## Файлы

- [`code/`](code/) — подготовка выборок, признаки, обучение и проверки.
- [`results/`](results/) — сохранённые агрегаты восьмого коммита, включая
  [метрики по фолдам](results/metrics.csv), [сводку абляций](results/ablation_summary.csv),
  [калибровку](results/calibration.csv), [параметры и контрольные суммы](results/manifest.json).
- Исходные `candidates.csv`, `jobs.csv`, `history.csv` и общие модули подготовки
  данных остаются в родительской папке `notebooks/`; их не копируем и не переносим.
- Публичная точка входа — [`prediction/offer_pred.py`](../../prediction/offer_pred.py).

## Проверки из корня репозитория

```bash
uv run python notebooks/offer/code/offer_quality_checks.py --data-dir notebooks
uv run python -m prediction.offer_smoke
```

Первая команда проверяет сохранённые результаты, исходную когорту и разбиения,
вторая — контракт сервиса и целостность замороженной модели. Переобучение не требуется.
Запуск ноутбуков возможен из корня проекта, `notebooks/` или `notebooks/offer/`.
Выполненные ячейки и результаты исследования сохранены; для просмотра не нужно
заново запускать вычислительно затратные эксперименты.

Для воспроизведения сохранённых конфигураций обучения (долгий запуск):

```bash
uv run python notebooks/offer/code/offer_quality.py --data-dir notebooks --output ../offer_quality_recalculated --group-calibration
```

Сохранённые результаты не являются новой независимой оценкой. Итоговый выбор
модели и замена артефактов выполняются отдельно после командного исследования.

### Проверка новых вакансий и кандидатов

- [Ноутбук с результатами](offer_entity_split.ipynb), [сводная таблица](results/entity_split/summary.csv), [пересечения](results/entity_split/overlap.csv).
- Проверка сохранённых агрегатов: `uv run python notebooks/offer/code/offer_entity_split_checks.py --results notebooks/offer/results/entity_split --data-dir notebooks`.
- Пересчёт с RF500: `uv run python notebooks/offer/code/offer_entity_split.py --data-dir notebooks --output ../offer_entity_split_rf500 --trees 500`. Сохранённое исследование использует RF120 и отдельно сравнивает модели без прогноза этапа.

### Зарплатные признаки и векторное соответствие

- [Ноутбук](offer_enrichment.ipynb), [сводная таблица](results/enrichment/summary.csv), [метрики по фолдам](results/enrichment/metrics.csv), [парные дельты](results/enrichment/deltas.csv), [параметры и контрольные суммы](results/enrichment/manifest.json).
- Использованы идеи [зарплатных признаков](../interview_temporal/interview_salary_features.ipynb) и [LSA](../embeddings/skill_embeddings.ipynb). TF-IDF/SVD, импутация и масштабирование обучаются внутри фолдов; готовые глобальные эмбеддинги не используются.
- Проверка: `uv run python notebooks/offer/code/offer_enrichment_checks.py --results notebooks/offer/results/enrichment --data-dir notebooks --reference notebooks/offer/results/entity_split`.
- Воспроизведение (не требуется для просмотра): `uv run python notebooks/offer/code/offer_enrichment.py --data-dir notebooks --output ../offer_enrichment_recalculated --trees 120`.
- Временной срез `new_both` исключает ID, встречавшиеся в обучении модели оффера; он не исключает дополнительно сущности из более раннего корпуса RF. Исследованные внешние фолды не являются независимым финальным тестом. Сервисные артефакты не изменены.
