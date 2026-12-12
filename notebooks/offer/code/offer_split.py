"""Временное разделение историй JTH для оценки модели оффера.

В модуле сохраняются все истории; наблюдения без ранней даты и с годом
начала от 2025 года выделяются в отдельные группы. Формирование признаков
на базе кандидата и вакансии не использует сведения о последующих этапах отбора.
"""

from __future__ import annotations

import pandas as pd

from offer_dataset import prepare_offer_targets, validate_keys


SPLIT_ORDER = (
    "train",
    "validation",
    "test",
    "recent_2025_plus",
    "missing_early_date",
)


def assign_temporal_splits(targets: pd.DataFrame) -> pd.DataFrame:
    """Разделяет истории по году *ранней* даты взаимодействия.

    Train: до конца 2022 года; validation: 2023; test: 2024.
    Истории 2025+ и без ранней даты не входят в основное сравнение моделей.
    """
    required = {"application_id", "candidate_id", "job_id", "target_offer", "split_date"}
    missing = required.difference(targets.columns)
    if missing:
        raise ValueError(f"Отсутствуют поля для разделения: {sorted(missing)}")
    if targets["application_id"].isna().any() or targets["application_id"].duplicated().any():
        raise ValueError("application_id должен быть уникален и заполнен")
    if targets["candidate_id"].isna().any() or targets["job_id"].isna().any():
        raise ValueError("Идентификаторы кандидата и вакансии не могут быть пустыми")
    if targets["target_offer"].isna().any() or not targets["target_offer"].isin([0, 1]).all():
        raise ValueError("target_offer должен содержать только 0 и 1")

    result = targets.copy()
    result["split_date"] = pd.to_datetime(result["split_date"], errors="coerce")
    years = result["split_date"].dt.year
    if years.notna().any() and (years.dropna() < 2018).any():
        raise ValueError("Обнаружены ранние даты до 2018 года: требуется отдельное решение")

    result["split_year"] = years.astype("Int64")
    result["split"] = "missing_early_date"
    result.loc[years.le(2022).fillna(False), "split"] = "train"
    result.loc[years.eq(2023).fillna(False), "split"] = "validation"
    result.loc[years.eq(2024).fillna(False), "split"] = "test"
    result.loc[years.ge(2025).fillna(False), "split"] = "recent_2025_plus"
    return result


def split_summary(splits: pd.DataFrame) -> pd.DataFrame:
    """Количество историй и офферов по группам разделения."""
    counts = splits.groupby("split", observed=True)["target_offer"].agg(
        histories="size", offers="sum"
    )
    counts = counts.reindex(SPLIT_ORDER, fill_value=0)
    counts["offer_rate_pct"] = (
        100 * counts["offers"] / counts["histories"].where(counts["histories"].ne(0))
    ).round(2)
    return counts.reset_index()


def overlap_summary(splits: pd.DataFrame) -> pd.DataFrame:
    """Оценивает пересечения более позднего периода с более ранним.

    Повторы кандидатов не удаляются, статистика нужна для оценки
    потенциальной зависимости историй при валидации.
    """
    pairs = (("train", "validation"), ("train", "test"), ("validation", "test"))
    report = []
    for first_name, second_name in pairs:
        first = splits.loc[splits["split"].eq(first_name)]
        second = splits.loc[splits["split"].eq(second_name)]
        shared_candidates = set(first["candidate_id"]) & set(second["candidate_id"])
        shared_jobs = set(first["job_id"]) & set(second["job_id"])
        first_pairs = set(zip(first["candidate_id"], first["job_id"]))
        repeat_pair_mask = pd.Series(
            [p in first_pairs for p in zip(second["candidate_id"], second["job_id"])],
            index=second.index,
            dtype=bool,
        )
        candidate_mask = second["candidate_id"].isin(shared_candidates)
        report.append({
            "earlier": first_name,
            "later": second_name,
            "shared_candidates": len(shared_candidates),
            "later_rows_with_shared_candidate": int(candidate_mask.sum()),
            "later_offers_with_shared_candidate": int(second.loc[candidate_mask, "target_offer"].sum()),
            "shared_jobs": len(shared_jobs),
            "later_rows_with_repeated_pair": int(repeat_pair_mask.sum()),
        })
    return pd.DataFrame(report)


def candidate_disjoint_evaluation(splits: pd.DataFrame) -> pd.DataFrame:
    """Консервативная альтернативная проверка без пересечения кандидатов.

    Train сохраняется полностью. Из validation исключаются кандидаты из
    train. Из test исключаются кандидаты из *исходных* train и validation.
    Оригинальное разбиение не меняется; возвращается отдельная выборка.
    """
    train = splits.loc[splits["split"].eq("train")]
    validation = splits.loc[splits["split"].eq("validation")]
    test = splits.loc[splits["split"].eq("test")]
    seen_in_train = set(train["candidate_id"])
    seen_before_test = seen_in_train | set(validation["candidate_id"])

    clean_val = validation.loc[~validation["candidate_id"].isin(seen_in_train)]
    clean_test = test.loc[~test["candidate_id"].isin(seen_before_test)]
    result = pd.concat([train, clean_val, clean_test], ignore_index=True)

    candidate_sets = {
        part: set(result.loc[result["split"].eq(part), "candidate_id"])
        for part in ("train", "validation", "test")
    }
    assert not (candidate_sets["train"] & candidate_sets["validation"])
    assert not (candidate_sets["train"] & candidate_sets["test"])
    assert not (candidate_sets["validation"] & candidate_sets["test"])
    return result


def assemble_candidate_job_data(
    candidates: pd.DataFrame,
    jobs: pd.DataFrame,
    splits: pd.DataFrame,
) -> pd.DataFrame:
    """Присоединяет исходные профили без полей результатов отбора.

    На выходе метаданные истории и столбцы candidate_*/job_*.
    Полученные колонки ещё не являются готовой матрицей ML-признаков:
    фильтрация полей и обучение преобразований выполняются отдельно.
    """
    validate_keys(candidates, jobs, splits)
    candidate_fields = candidates.rename(
        columns={c: f"candidate_{c}" for c in candidates.columns if c != "candidate_id"}
    )
    job_fields = jobs.rename(
        columns={c: f"job_{c}" for c in jobs.columns if c != "job_id"}
    )
    data = splits.merge(candidate_fields, how="left", on="candidate_id", validate="many_to_one")
    data = data.merge(job_fields, how="left", on="job_id", validate="many_to_one")
    if len(data) != len(splits) or data["application_id"].duplicated().any():
        raise ValueError("Объединение профилей изменило число историй")
    return data


def prepare_split_data(
    candidates: pd.DataFrame, jobs: pd.DataFrame, history: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Подготавливает служебную таблицу разделения и объединённые сырые профили."""
    validate_keys(candidates, jobs, history)
    splits = assign_temporal_splits(prepare_offer_targets(history))
    data = assemble_candidate_job_data(candidates, jobs, splits)
    return splits, data
