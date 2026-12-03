"""
Компактная выборка признаков поверх dataset.py.

Использование:
    from compact_dataset import prepare_compact_dataset
    df = prepare_compact_dataset(data_dir=".", max_features=300)

Функция не меняет dataset.py. Она:
- вызывает prepare_dataset() для объединения, навыков и matching;
- восстанавливает интервальные признаки опыта из исходных CSV;
- оставляет направления вакансий, опыт/ключевые признаки кандидата,
  требования вакансии, все match_* и ограниченное число навыков/стека;
- гарантирует не более max_features столбцов.
"""

from pathlib import Path
from typing import Optional
import re

import pandas as pd

from dataset import prepare_dataset


def _range_to_number(value):
    """
    Преобразует диапазон в числовую оценку:
      '0-2 years' -> 1
      '3-6 years' -> 4.5
      '5-10' -> 7.5
      '+6 years' -> 7 (условная оценка: нижняя граница + 1)
      '>=30' -> 30 (нижняя граница)
    Числа оставляет числами, пустые значения -> NA.
    """
    if pd.isna(value):
        return pd.NA

    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip().lower()
    if not text or text in {"nan", "none", "null", "n/a"}:
        return pd.NA

    text = text.replace(",", ".")
    text = re.sub(r"\s*(years?|yrs?|months?|mos?)\s*", "", text)

    # Диапазон: 0-2, 3-6, 12-24.
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*[-–—]\s*(\d+(?:\.\d+)?)", text)
    if match:
        low, high = map(float, match.groups())
        return (low + high) / 2

    # Открытый диапазон снизу: >=30, >30.
    match = re.fullmatch(r">=?\s*(\d+(?:\.\d+)?)", text)
    if match:
        return float(match.group(1))

    # Формат +6 years — используем нижнюю границу + 1 как приближение.
    match = re.fullmatch(r"\+\s*(\d+(?:\.\d+)?)", text)
    if match:
        return float(match.group(1)) + 1.0

    # Одиночное число.
    match = re.fullmatch(r"\d+(?:\.\d+)?", text)
    if match:
        return float(text)

    return pd.NA


def _restore_interval_features(full, data_dir, candidates_path, jobs_path):
    """Восстанавливает диапазонные значения из исходников после prepare_dataset."""
    base = Path(data_dir)
    c_path = Path(candidates_path) if candidates_path else base / "candidates.csv"
    j_path = Path(jobs_path) if jobs_path else base / "jobs.csv"

    # Для каждого итогового признака указываем исходный столбец и таблицу.
    candidate_restore = {
        "candidate_years_experience": "years_experience",
        "candidate_llm_years_of_work_experience": "llm_years_of_work_experience",
        "candidate_llm_average_job_duration_months": "llm_average_job_duration_months",
    }
    job_restore = {
        "job_years_experience": "years_experience",
    }

    if c_path.exists():
        candidates = pd.read_csv(c_path, usecols=lambda c: c in {
            "candidate_id", *candidate_restore.values()
        })
        for target, source in candidate_restore.items():
            if source in candidates.columns and target in full.columns:
                lookup = candidates.set_index("candidate_id")[source].map(_range_to_number)
                full[target] = pd.to_numeric(
                    full["candidate_id"].map(lookup), errors="coerce"
                )

    if j_path.exists():
        jobs = pd.read_csv(j_path, usecols=lambda c: c in {
            "job_id", *job_restore.values()
        })
        for target, source in job_restore.items():
            if source in jobs.columns and target in full.columns:
                lookup = jobs.set_index("job_id")[source].map(_range_to_number)
                full[target] = pd.to_numeric(
                    full["job_id"].map(lookup), errors="coerce"
                )

    # job_llm_required_years_of_work_experience в исходнике обычно числовой,
    # но безопасно нормализуем его и на случай строкового диапазона.
    if "job_llm_required_years_of_work_experience" in full.columns:
        full["job_llm_required_years_of_work_experience"] = pd.to_numeric(
            full["job_llm_required_years_of_work_experience"].map(_range_to_number),
            errors="coerce",
        )

    return full


def prepare_compact_dataset(
    data_dir: str | Path = ".",
    candidates_path: Optional[str | Path] = None,
    jobs_path: Optional[str | Path] = None,
    history_path: Optional[str | Path] = None,
    max_features: int = 300,
    max_candidate_skill_features: Optional[int] = None,
    max_job_stack_features: Optional[int] = None,
    category_maps: Optional[dict] = None,
    return_category_maps: bool = False,
    drop_unmatched: bool = True,
):
    """
    Возвращает компактный числовой DataFrame (по умолчанию максимум 300 колонок).

    Включает:
      - application_id, candidate_id, job_id, target_interview;
      - бинарные направления вакансии job_category__*;
      - опыт и выбранные характеристики кандидата;
      - требуемый опыт/уровень вакансии;
      - ВСЕ match_* признаки;
      - частотный отбор навыков кандидата и стека вакансии.

    Диапазоны опыта заменяются серединой интервала. Для '+6 years'
    используется 7, для '>=30' — 30. Это приближённые числовые оценки,
    а не точные значения из резюме.

    Важно: частотный отбор навыков здесь рассчитан по всей переданной таблице.
    Для строгой оценки модели список навыков следует отбирать только на train.
    """
    full, maps = prepare_dataset(
        data_dir=data_dir,
        candidates_path=candidates_path,
        jobs_path=jobs_path,
        history_path=history_path,
        category_maps=category_maps,
        return_category_maps=True,
        keep_raw_lists=False,
        drop_unmatched=drop_unmatched,
    )

    full = _restore_interval_features(
        full, data_dir, candidates_path, jobs_path
    )

    id_target = [
        c for c in ("application_id", "candidate_id", "job_id", "target_interview")
        if c in full.columns
    ]

    # Категория именно вакансии; не добавляем категорию кандидата в основной
    # набор, чтобы модель ориентировалась на направление конкретной вакансии.
    job_category_cols = [
        c for c in full.columns if c.startswith("job_category__")
    ]

    candidate_priority = [
        "candidate_years_experience",
        "candidate_llm_years_of_work_experience",
        "candidate_llm_number_of_previous_positions",
        "candidate_llm_number_of_unique_employers",
        "candidate_llm_average_job_duration_months",
        "candidate_llm_years_of_management_roles",
        "candidate_llm_number_of_career_gaps",
        "candidate_llm_highest_diploma",
        "candidate_llm_seniority_level",
        "candidate_llm_management_experience",
        "candidate_llm_leadership_experience",
    ]
    candidate_base = [c for c in candidate_priority if c in full.columns]

    job_priority = [
        "job_years_experience",
        "job_llm_required_years_of_work_experience",
        "job_llm_seniority_level",
    ]
    job_base = [c for c in job_priority if c in full.columns]

    # Все matching-признаки сохраняются независимо от их количества.
    match_cols = [c for c in full.columns if c.startswith("match_")]

    candidate_skill_prefixes = (
        "candidate_skills__",
        "candidate_llm_hard_skills__",
        "candidate_llm_soft_skills__",
        "candidate_llm_programming_languages__",
        "candidate_llm_tools_technologies__",
    )
    job_stack_prefixes = (
        "job_skills__",
        "job_llm_hard_skills__",
        "job_llm_programming_languages__",
        "job_llm_tools_technologies__",
    )

    candidate_skill_cols = [
        c for c in full.columns if c.startswith(candidate_skill_prefixes)
    ]
    job_stack_cols = [
        c for c in full.columns if c.startswith(job_stack_prefixes)
    ]

    fixed_cols = list(dict.fromkeys(
        id_target + job_category_cols + candidate_base + job_base + match_cols
    ))
    skill_budget = max_features - len(fixed_cols)

    if skill_budget < 0:
        raise ValueError(
            f"Обязательные признаки, категории и matching занимают "
            f"{len(fixed_cols)} столбцов — больше лимита {max_features}. "
            "Увеличь max_features или сократи фиксированный набор."
        )

    if max_candidate_skill_features is None and max_job_stack_features is None:
        candidate_budget = skill_budget // 2
        job_budget = skill_budget - candidate_budget
    elif max_candidate_skill_features is None:
        job_budget = min(max(0, int(max_job_stack_features)), skill_budget)
        candidate_budget = skill_budget - job_budget
    elif max_job_stack_features is None:
        candidate_budget = min(max(0, int(max_candidate_skill_features)), skill_budget)
        job_budget = skill_budget - candidate_budget
    else:
        candidate_budget = min(max(0, int(max_candidate_skill_features)), skill_budget)
        job_budget = min(
            max(0, int(max_job_stack_features)),
            skill_budget - candidate_budget,
        )

    def choose_frequent(columns, budget):
        ranked = sorted(
            columns,
            key=lambda col: (-int(full[col].fillna(0).sum()), col.casefold()),
        )
        return ranked[:max(0, budget)]

    selected_candidate_skills = choose_frequent(
        candidate_skill_cols, candidate_budget
    )
    selected_job_stack = choose_frequent(job_stack_cols, job_budget)

    selected_cols = list(dict.fromkeys(
        fixed_cols + selected_candidate_skills + selected_job_stack
    ))
    compact = full.loc[:, selected_cols].copy()

    # Все признаки кроме ID должны быть числовыми.
    id_cols = {"application_id", "candidate_id", "job_id"}
    non_numeric = [
        c for c in compact.columns
        if c not in id_cols and not pd.api.types.is_numeric_dtype(compact[c])
    ]
    if non_numeric:
        raise TypeError(f"Обнаружены нечисловые столбцы: {non_numeric[:20]}")

    if compact.shape[1] > max_features:
        raise RuntimeError(
            f"Получено {compact.shape[1]} столбцов при лимите {max_features}."
        )

    compact = compact.reset_index(drop=True)
    compact.attrs["selected_candidate_skill_columns"] = selected_candidate_skills
    compact.attrs["selected_job_stack_columns"] = selected_job_stack
    compact.attrs["candidate_skill_columns_available"] = len(candidate_skill_cols)
    compact.attrs["job_stack_columns_available"] = len(job_stack_cols)
    compact.attrs["candidate_skill_columns_omitted"] = (
        len(candidate_skill_cols) - len(selected_candidate_skills)
    )
    compact.attrs["job_stack_columns_omitted"] = (
        len(job_stack_cols) - len(selected_job_stack)
    )

    if return_category_maps:
        return compact, maps
    return compact

