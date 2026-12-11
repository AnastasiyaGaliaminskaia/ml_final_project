"""Подготовка целевой переменной оффера на данных JTH."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


EARLY_STAGE_COLUMNS = (
    "spontaneous_application_date",
    "shortlist_date",
    "qualification_date",
    "resume_sent_to_company_date",
)
OFFER_COLUMNS = ("job_offer_proposed_date", "job_offer_accepted_date")
HISTORY_REQUIRED = (
    "application_id", "candidate_id", "job_id",
    *EARLY_STAGE_COLUMNS, *OFFER_COLUMNS,
    "end_of_process_date",
)


def _require_columns(frame: pd.DataFrame, required: tuple[str, ...], source: str) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"В {source} отсутствуют необходимые столбцы: {missing}")


def validate_keys(candidates: pd.DataFrame, jobs: pd.DataFrame, history: pd.DataFrame) -> None:
    """Проверяет уникальность идентификаторов и внешние ключи историй."""
    for name, frame, key in (
        ("candidates.csv", candidates, "candidate_id"),
        ("jobs.csv", jobs, "job_id"),
        ("history.csv", history, "application_id"),
    ):
        _require_columns(frame, (key,), name)
        if frame[key].isna().any():
            raise ValueError(f"В {name} есть пустые значения {key}")
        if frame[key].duplicated().any():
            raise ValueError(f"В {name} нарушена уникальность {key}")

    _require_columns(history, ("candidate_id", "job_id"), "history.csv")
    for key, reference, name in (
        ("candidate_id", candidates["candidate_id"], "candidates.csv"),
        ("job_id", jobs["job_id"], "jobs.csv"),
    ):
        missing = history[key].isna() | ~history[key].isin(reference)
        if missing.any():
            raise ValueError(
                f"В history.csv {int(missing.sum())} записей без связи с {name} по {key}"
            )


def load_jth(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Читает справочники кандидатов, вакансий и истории взаимодействий."""
    base = Path(data_dir)
    frames = []
    for name, id_col in (
        ("candidates.csv", "candidate_id"),
        ("jobs.csv", "job_id"),
        ("history.csv", "application_id"),
    ):
        path = base / name
        if not path.is_file():
            raise FileNotFoundError(f"Не найден исходный файл: {path}")
        id_types = {id_col: "string"}
        if name == "history.csv":
            id_types.update({"candidate_id": "string", "job_id": "string"})
        frames.append(pd.read_csv(path, dtype=id_types, low_memory=False))

    candidates, jobs, history = frames
    _require_columns(history, HISTORY_REQUIRED, "history.csv")
    validate_keys(candidates, jobs, history)
    return candidates, jobs, history


def prepare_offer_targets(history: pd.DataFrame) -> pd.DataFrame:
    """Строит target_offer и наблюдаемую раннюю дату для каждой application_id.

    Нулевой таргет означает отсутствие записи об оффере, а не подтверждённый отказ.
    """
    _require_columns(history, HISTORY_REQUIRED, "history.csv")
    if history["application_id"].isna().any() or history["application_id"].duplicated().any():
        raise ValueError("application_id должен быть заполнен и уникален")

    result = history[["application_id", "candidate_id", "job_id"]].copy()
    result["target_offer"] = history.loc[:, OFFER_COLUMNS].notna().any(axis=1).astype("int8")
    early_dates = history.loc[:, EARLY_STAGE_COLUMNS].apply(
        pd.to_datetime, errors="coerce", format="%Y-%m-%d"
    )
    result["split_date"] = early_dates.min(axis=1)
    return result
