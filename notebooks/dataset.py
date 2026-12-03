"""
dataset.py — подготовка числового датасета для прогноза приглашения на интервью.

Зависимости: pandas, numpy

Пример:
    from dataset import prepare_dataset

    df, category_maps = prepare_dataset(
        data_dir=".",
        return_category_maps=True
    )

    # Идентификаторы и target не передаём в X
    X = df.drop(columns=[
        "application_id", "candidate_id", "job_id", "target_interview"
    ])
    y = df["target_interview"]

    # category_maps можно сохранить и повторно использовать:
    import json
    with open("category_maps.json", "w", encoding="utf-8") as f:
        json.dump(category_maps, f, ensure_ascii=False, indent=2)

Все признаки в возвращаемом DataFrame числовые (кроме ID, которые остаются
исходными для идентификации строк). Категориальные значения кодируются
отдельным словарём для каждого столбца. Списковые поля через ';' превращаются
в multi-hot признаки. Редкие навыки не удаляются.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import json
import re

import numpy as np
import pandas as pd


# Списковые признаки: каждый токен станет отдельным бинарным столбцом.
CANDIDATE_LIST_COLS = [
    "skills",
    "llm_languages_spoken",
    "llm_industry_domains",
    "llm_hard_skills",
    "llm_soft_skills",
    "llm_programming_languages",
    "llm_tools_technologies",
    "llm_certifications",
    "llm_hobbies",
    "llm_values",
]

JOB_LIST_COLS = [
    "skills",
    "llm_industry_domains",
    "llm_company_values",
    "llm_required_languages_spoken",
    "llm_hard_skills",
    "llm_soft_skills",
    "llm_programming_languages",
    "llm_tools_technologies",
    "llm_certifications",
]

# Числовые признаки, которые содержат полезную информацию.
CANDIDATE_NUMERIC_COLS = [
    "years_experience",
    "actual_salary",
    "actual_daily_salary",
    "llm_years_of_work_experience",
    "llm_number_of_previous_positions",
    "llm_number_of_unique_employers",
    "llm_years_of_management_roles",
    "llm_average_job_duration_months",
    "llm_number_of_career_gaps",
    "llm_estimated_salary_eur_per_year",
]

JOB_NUMERIC_COLS = [
    "years_experience",
    "salary",
    "daily_rate",
    "llm_salary_estimation_eur_per_year",
    "llm_required_years_of_work_experience",
]

# Категориальные поля будут преобразованы в числа через отдельные map.
CANDIDATE_CATEGORICAL_COLS = [
    "contract_type",
    "llm_highest_diploma",
    "llm_client_facing_role",
    "llm_seniority_level",
    "llm_graduation_recency",
    "llm_from_top_university",
    "llm_multiple_degrees",
    "llm_ongoing_education",
    "llm_management_experience",
    "llm_entrepreneurial_experience",
    "llm_startup_experience",
    "llm_large_company_experience",
    "llm_freelance_experience",
    "llm_contract_experience",
    "llm_international_work_experience",
    "llm_remote_work_experience",
    "llm_leadership_experience",
    "llm_volunteer_experience",
    "llm_has_publications",
    "llm_has_patents",
    "llm_has_portfolio_or_github_or_website",
    "llm_has_linkedin",
    "llm_participated_in_competitions",
]

JOB_CATEGORICAL_COLS = [
    "contract_type",
    "llm_remote_possible",
    "llm_seniority_level",
    "llm_required_lowest_diploma",
    "llm_required_management_experience",
    "llm_is_startup",
    "llm_is_large_company",
    "llm_required_freelance_experience",
    "llm_required_contract_experience",
    "llm_required_international_work_experience",
    "llm_required_leadership_experience",
    "llm_client_facing_role",
]

# Сопоставляем именно одноимённые группы кандидата и требований вакансии.
# Профессиональные направления взяты из фактической таксономии expertise_area
# в jobs.csv / candidates.csv. Это multi-label признаки: у записи может быть
# несколько направлений одновременно. _rare_* не является направлением.
PROFESSIONAL_CATEGORIES = [
    "cloud & infrastructure",
    "data",
    "development",
    "electronics",
    "functional",
    "management",
    "mobile",
    "product & design",
    "qa",
    "recruitment",
    "sales & digital marketing",
    "training",
]

MATCH_PAIRS = [
    ("skills", "skills", "skills"),
    ("llm_languages_spoken", "llm_required_languages_spoken", "languages"),
    ("llm_industry_domains", "llm_industry_domains", "industry_domains"),
    ("llm_hard_skills", "llm_hard_skills", "hard_skills"),
    ("llm_soft_skills", "llm_soft_skills", "soft_skills"),
    ("llm_programming_languages", "llm_programming_languages", "programming_languages"),
    ("llm_tools_technologies", "llm_tools_technologies", "tools_technologies"),
    ("llm_certifications", "llm_certifications", "certifications"),
]


def _tokens(value) -> list[str]:
    """Разбивает список через ';', нормализует регистр и пробелы."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        parts = [str(x) for x in value]
    else:
        try:
            if pd.isna(value):
                return []
        except (TypeError, ValueError):
            pass
        parts = re.split(r"[;]", str(value))
    return sorted({
        p.strip().casefold()
        for p in parts
        if p.strip() and p.strip().casefold() not in {"nan", "none", "null", "n/a"}
    })


def _safe_col_name(value: str) -> str:
    """Делает токен пригодным для имени столбца."""
    value = value.strip().casefold()
    value = re.sub(r"[^0-9a-zа-яё]+", "_", value, flags=re.IGNORECASE)
    return value.strip("_")


def _add_multihot(df: pd.DataFrame, source_col: str) -> tuple[pd.DataFrame, list[str]]:
    """Разворачивает один list-column в бинарные признаки; редкие токены сохраняются."""
    if source_col not in df.columns:
        return df, []

    from sklearn.preprocessing import MultiLabelBinarizer

    token_rows = df[source_col].map(_tokens)
    mlb = MultiLabelBinarizer(sparse_output=False)
    matrix = mlb.fit_transform(token_rows)
    created = []
    used = set(df.columns)
    for token in mlb.classes_:
        base_name = f"{source_col}__{_safe_col_name(token)}"
        name = base_name
        suffix = 2
        while name in used:
            name = f"{base_name}_{suffix}"
            suffix += 1
        used.add(name)
        created.append(name)
    encoded = pd.DataFrame(matrix, columns=created, index=df.index, dtype="int8")
    # concat быстрее и не фрагментирует DataFrame при тысячах признаков.
    return pd.concat([df, encoded], axis=1), created


def _add_professional_category_features(df: pd.DataFrame) -> pd.DataFrame:
    """Создаёт multi-hot направления для вакансии и кандидата.

    Для вакансии приоритет у llm_expertise_area, если оно заполнено;
    иначе используется expertise_area. Для кандидата аналогично.
    Не пытаемся кодировать job_category/llm_job_category как сотни
    отдельных классов: это свободные составные названия должностей.
    """
    for prefix in ("candidate", "job"):
        llm_col = f"{prefix}_llm_expertise_area"
        base_col = f"{prefix}_expertise_area"
        if llm_col not in df.columns and base_col not in df.columns:
            continue

        llm_values = df[llm_col].map(_tokens) if llm_col in df.columns else pd.Series([[] for _ in range(len(df))], index=df.index)
        base_values = df[base_col].map(_tokens) if base_col in df.columns else pd.Series([[] for _ in range(len(df))], index=df.index)
        selected = pd.Series(
            [llm_values.iloc[i] if llm_values.iloc[i] else base_values.iloc[i]
             for i in range(len(df))],
            index=df.index,
        )
        for category in PROFESSIONAL_CATEGORIES:
            safe = _safe_col_name(category)
            df[f"{prefix}_category__{safe}"] = selected.map(
                lambda values, c=category: int(c in values)
            ).astype("int8")
        df[f"{prefix}_category__known"] = selected.map(
            lambda values: int(any(v in PROFESSIONAL_CATEGORIES for v in values))
        ).astype("int8")

    # Единственное поле category для вакансии не является порядковым числом:
    # вместо него используем job_category__* бинарные признаки выше.
    return df


def _add_matching_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет count и coverage по каждой паре списков кандидата и вакансии."""
    all_candidate_sets = []
    all_job_sets = []

    for c_col, j_col, label in MATCH_PAIRS:
        c_name = f"candidate_{c_col}"
        j_name = f"job_{j_col}"
        if c_name not in df.columns or j_name not in df.columns:
            continue

        c_sets = df[c_name].map(set)
        j_sets = df[j_name].map(set)
        counts = [
            len(c_sets.iloc[i] & j_sets.iloc[i])
            for i in range(len(df))
        ]
        required = j_sets.map(len)
        has_required = required.gt(0)

        df[f"match_{label}_count"] = counts
        df[f"match_{label}_ratio"] = [
            (counts[i] / required.iloc[i]) if required.iloc[i] else np.nan
            for i in range(len(df))
        ]
        df[f"match_{label}_has_requirements"] = has_required.astype("int8")

        all_candidate_sets.append(c_sets)
        all_job_sets.append(j_sets)

    if all_candidate_sets:
        total_counts = np.zeros(len(df), dtype=int)
        total_required = np.zeros(len(df), dtype=int)
        for c_sets, j_sets in zip(all_candidate_sets, all_job_sets):
            for i in range(len(df)):
                total_counts[i] += len(c_sets.iloc[i] & j_sets.iloc[i])
                total_required[i] += len(j_sets.iloc[i])

        df["match_total_count"] = total_counts
        df["match_ratio"] = [
            total_counts[i] / total_required[i] if total_required[i] else np.nan
            for i in range(len(df))
        ]
        df["match_has_requirements"] = (total_required > 0).astype("int8")

    return df


def _encode_categoricals(
    df: pd.DataFrame,
    categorical_cols: list[str],
    category_maps: Optional[dict] = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Кодирует каждую категориальную колонку своим map:
    значение -> целое число. Пропуски остаются NaN, неизвестные категории = -1.

    Переданный category_maps используется для одинакового кодирования train/test.
    """
    maps = {} if category_maps is None else dict(category_maps)

    for col in categorical_cols:
        if col not in df.columns:
            continue

        values = df[col].astype("string").str.strip()
        values = values.mask(values.eq("") | values.str.casefold().isin(["nan", "none", "null"]))

        if col not in maps:
            categories = sorted(values.dropna().unique().tolist(), key=lambda x: str(x).casefold())
            maps[col] = {str(value): int(i) for i, value in enumerate(categories)}

        mapping = maps[col]
        encoded = values.map(lambda x: mapping.get(str(x), -1) if pd.notna(x) else np.nan)
        df[col] = pd.to_numeric(encoded, errors="coerce")

    return df, maps


def prepare_dataset(
    data_dir: str | Path = ".",
    candidates_path: Optional[str | Path] = None,
    jobs_path: Optional[str | Path] = None,
    history_path: Optional[str | Path] = None,
    category_maps: Optional[dict] = None,
    return_category_maps: bool = False,
    keep_raw_lists: bool = False,
    drop_unmatched: bool = True,
):
    """
    Загружает и объединяет candidates.csv, jobs.csv, history.csv.

    Возвращает DataFrame. Если return_category_maps=True, возвращает
    (DataFrame, category_maps), чтобы map можно было повторно применить
    к другим данным.

    Целевая переменная:
        target_interview = 1, если заполнена хотя бы одна дата 1st–4th interview.

    Не включаются в признаки:
        даты этапов отбора, last_stage_reached, application_source,
        пол, национальность, возраст, zipcode, source и create_date.

    Идентификаторы сохраняются в DataFrame для контроля, но их надо исключить
    из X перед обучением.
    """
    base = Path(data_dir)
    c_path = Path(candidates_path) if candidates_path else base / "candidates.csv"
    j_path = Path(jobs_path) if jobs_path else base / "jobs.csv"
    h_path = Path(history_path) if history_path else base / "history.csv"

    candidates = pd.read_csv(c_path)
    jobs = pd.read_csv(j_path)
    history = pd.read_csv(h_path)

    required = {
        "candidates": (candidates, {"candidate_id"}),
        "jobs": (jobs, {"job_id"}),
        "history": (history, {
            "application_id", "candidate_id", "job_id",
            "1st_interview_date", "2nd_interview_date",
            "3rd_interview_date", "4th_interview_date",
        }),
    }
    for table_name, (table, required_cols) in required.items():
        missing = required_cols - set(table.columns)
        if missing:
            raise ValueError(f"В {table_name} отсутствуют обязательные столбцы: {sorted(missing)}")

    c_cols = ["candidate_id"]
    c_cols += [x for x in CANDIDATE_NUMERIC_COLS + CANDIDATE_CATEGORICAL_COLS + CANDIDATE_LIST_COLS + ["expertise_area", "llm_expertise_area"] if x in candidates.columns]
    j_cols = ["job_id"]
    j_cols += [x for x in JOB_NUMERIC_COLS + JOB_CATEGORICAL_COLS + JOB_LIST_COLS + ["expertise_area", "llm_expertise_area"] if x in jobs.columns]

    # Удаляем возможные повторы в списках колонок, сохраняя порядок.
    c_cols = list(dict.fromkeys(c_cols))
    j_cols = list(dict.fromkeys(j_cols))

    interview_cols = [
        "1st_interview_date", "2nd_interview_date",
        "3rd_interview_date", "4th_interview_date",
    ]
    # Есть ли хотя бы одна дата собеседования
    has_interview_date = history[interview_cols].notna().any(axis=1)

    # Достигнут ли этап интервью или оффера
    has_interview_or_offer = (
        history["last_stage_reached"]
        .astype("string")
        .str.contains(r"interview|offer", case=False, na=False)
    )

    # Итоговый таргет
    target = (
        has_interview_date | has_interview_or_offer
    ).astype("int8")

    result = history[["application_id", "candidate_id", "job_id"]].copy()
    result["target_interview"] = target

    c_data = candidates[c_cols].rename(columns={
        col: f"candidate_{col}" for col in c_cols if col != "candidate_id"
    })
    j_data = jobs[j_cols].rename(columns={
        col: f"job_{col}" for col in j_cols if col != "job_id"
    })

    result = result.merge(
        c_data, on="candidate_id", how="left", validate="many_to_one"
    )
    result = result.merge(
        j_data, on="job_id", how="left", validate="many_to_one"
    )

    result = _add_professional_category_features(result)
    # Исходные multi-label строки нужны только для построения бинарных категорий.
    result = result.drop(columns=[
        c for c in ["candidate_expertise_area", "candidate_llm_expertise_area",
                    "job_expertise_area", "job_llm_expertise_area"]
        if c in result.columns
    ])

    if drop_unmatched:
        result = result[
            result["candidate_id"].isin(candidates["candidate_id"])
            & result["job_id"].isin(jobs["job_id"])
        ].copy()

    # Сначала разбираем list-columns в множества, чтобы корректно посчитать matching.
    raw_list_cols = [
        f"candidate_{x}" for x in CANDIDATE_LIST_COLS if f"candidate_{x}" in result.columns
    ] + [
        f"job_{x}" for x in JOB_LIST_COLS if f"job_{x}" in result.columns
    ]
    for col in raw_list_cols:
        result[col] = result[col].map(_tokens)

    result = _add_matching_features(result)

    # Multi-hot: сохраняем каждый найденный токен, включая редкие.
    for col in raw_list_cols:
        result, _ = _add_multihot(result, col)

    if not keep_raw_lists:
        result = result.drop(columns=raw_list_cols, errors="ignore")

    # Числовые исходные признаки.
    numeric_cols = [
        col for col in result.columns
        if col.startswith("candidate_") or col.startswith("job_")
    ]
    categorical_prefixed = {
        f"candidate_{x}" for x in CANDIDATE_CATEGORICAL_COLS
    } | {
        f"job_{x}" for x in JOB_CATEGORICAL_COLS
    }
    # Категориальные поля кодируем map; multi-hot и matching уже числовые.
    categorical_cols = [
        col for col in categorical_prefixed
        if col in result.columns
    ]
    result, maps = _encode_categoricals(
        result, categorical_cols, category_maps=category_maps
    )

    # Остальные признаки, которые должны быть числовыми, приводим к numeric.
    for col in numeric_cols:
        if col in result.columns and col not in categorical_cols:
            result[col] = pd.to_numeric(result[col], errors="coerce")

    # Проверяем, что все признаки, кроме ID, числовые.
    id_cols = ["application_id", "candidate_id", "job_id"]
    non_numeric = [
        col for col in result.columns
        if col not in id_cols and not pd.api.types.is_numeric_dtype(result[col])
    ]
    if non_numeric:
        raise TypeError(f"Остались нечисловые столбцы: {non_numeric[:20]}")

    result = result.reset_index(drop=True)

    if return_category_maps:
        return result, maps
    return result


def save_category_maps(category_maps: dict, path: str | Path = "category_maps.json") -> None:
    """Сохраняет категориальные словари в JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(category_maps, f, ensure_ascii=False, indent=2)


def load_category_maps(path: str | Path = "category_maps.json") -> dict:
    """Загружает ранее сохранённые категориальные словари."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    data = prepare_dataset(".", return_category_maps=True)
    df, maps = data
    print("Размер:", df.shape)
    print("Доля приглашений:", round(df["target_interview"].mean(), 4))
    print("Нечисловые признаки (кроме ID):", [
        c for c in df.columns
        if c not in {"application_id", "candidate_id", "job_id"}
        and not pd.api.types.is_numeric_dtype(df[c])
    ])
    print(df.head())




"""
Компактная выборка признаков поверх существующего dataset.py.

Использование:
    from compact_dataset import prepare_compact_dataset

    compact_df = prepare_compact_dataset(data_dir=".", max_features=300)

Функция вызывает существующую prepare_dataset(), затем оставляет только
нужные бизнесу группы признаков. Полный dataset.py не меняется.
"""






"""
Компактная выборка признаков поверх существующего dataset.py.

Использование:
    from compact_dataset import prepare_compact_dataset

    compact_df = prepare_compact_dataset(data_dir=".", max_features=300)

Функция вызывает существующую prepare_dataset(), затем оставляет только
нужные бизнесу группы признаков. Полный dataset.py не меняется.
"""

from pathlib import Path
from typing import Optional

import pandas as pd

from dataset import prepare_dataset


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
    Собирает компактный датасет не более чем из max_features столбцов.

    Включает:
      - ID и target_interview;
      - 12 бинарных направлений вакансии + известность категории;
      - количество лет опыта и несколько характеристик кандидата;
      - требуемый опыт и seniority вакансии;
      - ВСЕ столбцы match_* из полной версии;
      - наиболее частотные навыки кандидата и требования к стеку вакансии.

    Лимит max_features включает ID и target. Остаток после обязательных
    признаков распределяется между навыками кандидата и стеком вакансии.
    Если лимит навыковых признаков не задан явно, делится примерно 50/50.

    Редкие навыки не попадают в compact-таблицу, если не входят в лимит
    частотного отбора. Они остаются в полной таблице prepare_dataset().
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

    id_target = [
        c for c in ("application_id", "candidate_id", "job_id", "target_interview")
        if c in full.columns
    ]

    # Направления вакансии — фиксированные бинарные признаки таксономии.
    job_category_cols = [
        c for c in full.columns
        if c.startswith("job_category__")
    ]

    # Профиль кандидата и опыт.
    candidate_cols_priority = [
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
    candidate_base = [c for c in candidate_cols_priority if c in full.columns]

    # По вакансии — только требуемый опыт и уровень.
    job_cols_priority = [
        "job_years_experience",
        "job_llm_required_years_of_work_experience",
        "job_llm_seniority_level",
    ]
    job_base = [c for c in job_cols_priority if c in full.columns]

    # Сохраняем абсолютно все рассчитанные показатели соответствия.
    match_cols = [c for c in full.columns if c.startswith("match_")]

    # Стек вакансии и навыки кандидата. Сюда входят основные списковые поля,
    # а не зарплаты, сертификаты, хобби и прочие менее приоритетные группы.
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
    available_for_skills = max_features - len(fixed_cols)

    if available_for_skills < 0:
        raise ValueError(
            f"Обязательные признаки и matching занимают {len(fixed_cols)} столбцов, "
            f"это больше лимита {max_features}. Увеличь max_features."
        )

    if max_candidate_skill_features is None and max_job_stack_features is None:
        candidate_budget = available_for_skills // 2
        job_budget = available_for_skills - candidate_budget
    elif max_candidate_skill_features is None:
        job_budget = min(max(0, int(max_job_stack_features)), available_for_skills)
        candidate_budget = available_for_skills - job_budget
    elif max_job_stack_features is None:
        candidate_budget = min(max(0, int(max_candidate_skill_features)), available_for_skills)
        job_budget = available_for_skills - candidate_budget
    else:
        candidate_budget = min(max(0, int(max_candidate_skill_features)), available_for_skills)
        job_budget = min(
            max(0, int(max_job_stack_features)),
            available_for_skills - candidate_budget,
        )

    def choose_most_common(columns, limit):
        if limit <= 0:
            return []
        # Частота = число заявок, в которых навык присутствует.
        # При равной частоте сортировка по имени обеспечивает повторяемость.
        ranked = sorted(
            columns,
            key=lambda col: (-int(full[col].fillna(0).sum()), col.casefold()),
        )
        return ranked[:limit]

    selected_candidate_skills = choose_most_common(
        candidate_skill_cols, candidate_budget
    )
    selected_job_stack = choose_most_common(job_stack_cols, job_budget)

    selected_cols = list(dict.fromkeys(
        fixed_cols + selected_candidate_skills + selected_job_stack
    ))
    compact = full.loc[:, selected_cols].copy().reset_index(drop=True)

    if compact.shape[1] > max_features:
        raise RuntimeError(
            f"Получено {compact.shape[1]} столбцов, лимит — {max_features}."
        )

    # Метаданные отбора доступны через compact.attrs в текущей сессии.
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




def clean_missing_values(df):
    df = df.copy()

    # 1. Удаляем полностью пустые и избыточные признаки
    drop_cols = [
        "candidate_llm_years_of_management_roles",
        "candidate_years_experience",
        "job_years_experience"
    ]

    df = df.drop(columns=drop_cols, errors="ignore")

    # 2. Обрабатываем matching-признаки
    match_cols = [
        col for col in df.columns
        if col.startswith("match_") and col.endswith("_ratio")
    ]

    for col in match_cols:
        # Индикатор отсутствия требований
        indicator = col.replace("_ratio", "_missing")

        df[indicator] = df[col].isna().astype(int)

        # Если требований не было, устанавливаем 0
        df[col] = df[col].fillna(0)

    return df
