
"""
candidate_input.py

Создание признаков кандидата и вакансии для модели
прогнозирования вероятности приглашения на интервью.

Использует:
    interview_pred.py
    interview_model.joblib
    category_maps.json

Пример:
    from candidate_input import predict_candidate

    result = predict_candidate(
        candidate={
            "skills": "python, sql, docker",
            "hard_skills": "data analysis, machine learning",
            "programming_languages": "python",
            "tools_technologies": "docker, git",
            "years_experience": 6,
            "llm_years_of_work_experience": 6,
            "number_of_previous_positions": 3,
            "number_of_unique_employers": 2,
            "average_job_duration_months": 24,
            "highest_diploma": "master",
            "seniority_level": "middle"
        },
        vacancy={
            "category": "data",
            "skills": "python, sql",
            "hard_skills": "data analysis",
            "programming_languages": "python",
            "tools_technologies": "docker",
            "required_years_experience": 4
        }
    )

    print(f"Probability: {result:.2%}")
"""

from pathlib import Path
import json
import re
import warnings

import pandas as pd

from interview_pred import predict_interview_probability, load_model


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "interview_model.joblib"
MAPS_PATH = BASE_DIR / "category_maps.json"


# ============================================================
# 2. PROFESSIONAL CATEGORIES
# ============================================================

PROFESSIONAL_CATEGORIES = [
    "cloud infrastructure",
    "data",
    "development",
    "electronics",
    "functional",
    "management",
    "mobile",
    "product design",
    "qa",
    "recruitment",
    "sales digital marketing",
    "training",
]


# ============================================================
# 3. INPUT FIELD MAPPING
# ============================================================

CANDIDATE_NUMERIC_FIELDS = {
    "years_experience": "candidate_years_experience",
    "llm_years_of_work_experience":
        "candidate_llm_years_of_work_experience",
    "number_of_previous_positions":
        "candidate_llm_number_of_previous_positions",
    "number_of_unique_employers":
        "candidate_llm_number_of_unique_employers",
    "average_job_duration_months":
        "candidate_llm_average_job_duration_months",
    "years_of_management_roles":
        "candidate_llm_years_of_management_roles",
    "number_of_career_gaps":
        "candidate_llm_number_of_career_gaps",
}

JOB_NUMERIC_FIELDS = {
    "years_experience": "job_years_experience",
    "required_years_experience":
        "job_llm_required_years_of_work_experience",
}


CANDIDATE_CATEGORICAL_FIELDS = {
    "highest_diploma": "candidate_llm_highest_diploma",
    "seniority_level": "candidate_llm_seniority_level",
    "management_experience":
        "candidate_llm_management_experience",
    "leadership_experience":
        "candidate_llm_leadership_experience",
}

JOB_CATEGORICAL_FIELDS = {
    "seniority_level": "job_llm_seniority_level",
}


# Навыки кандидата и соответствующие группы признаков.
CANDIDATE_SKILL_GROUPS = {
    "skills": "candidate_skills",
    "hard_skills": "candidate_llm_hard_skills",
    "soft_skills": "candidate_llm_soft_skills",
    "programming_languages":
        "candidate_llm_programming_languages",
    "tools_technologies":
        "candidate_llm_tools_technologies",
}

# Навыки и технологии вакансии.
JOB_SKILL_GROUPS = {
    "skills": "job_skills",
    "hard_skills": "job_llm_hard_skills",
    "programming_languages":
        "job_llm_programming_languages",
    "tools_technologies":
        "job_llm_tools_technologies",
}


# Группы для автоматического расчёта matching.
MATCH_GROUPS = {
    "skills": (
        "candidate_skills",
        "job_skills",
        "skills"
    ),
    "languages": (
        "candidate_llm_languages_spoken",
        "job_llm_required_languages_spoken",
        "languages"
    ),
    "industry_domains": (
        "candidate_llm_industry_domains",
        "job_llm_industry_domains",
        "industry_domains"
    ),
    "hard_skills": (
        "candidate_llm_hard_skills",
        "job_llm_hard_skills",
        "hard_skills"
    ),
    "soft_skills": (
        "candidate_llm_soft_skills",
        "job_llm_soft_skills",
        "soft_skills"
    ),
    "programming_languages": (
        "candidate_llm_programming_languages",
        "job_llm_programming_languages",
        "programming_languages"
    ),
    "tools_technologies": (
        "candidate_llm_tools_technologies",
        "job_llm_tools_technologies",
        "tools_technologies"
    ),
    "certifications": (
        "candidate_llm_certifications",
        "job_llm_certifications",
        "certifications"
    ),
}


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def parse_list(value):
    """Преобразует строку с элементами через запятую в множество."""

    if value is None:
        return set()

    if isinstance(value, (list, tuple, set)):
        values = value
    else:
        values = re.split(r"[,;]", str(value))

    return {
        str(x).strip().casefold()
        for x in values
        if str(x).strip()
    }


def safe_name(value):
    """Преобразует значение в формат имени признака."""

    value = str(value).strip().casefold()
    value = re.sub(
        r"[^0-9a-zа-яё]+",
        "_",
        value,
        flags=re.IGNORECASE
    )

    return value.strip("_")


def load_maps():
    """Загружает сохранённые category_maps."""

    if not MAPS_PATH.exists():
        raise FileNotFoundError(
            f"Не найден файл category_maps.json: {MAPS_PATH}"
        )

    with open(MAPS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def encode_category(column, value, category_maps):
    """Кодирует категориальное значение через обученный map."""

    if value is None:
        return -1

    mapping = category_maps.get(column, {})

    normalized_mapping = {
        str(k).strip().casefold(): v
        for k, v in mapping.items()
    }

    return normalized_mapping.get(
        str(value).strip().casefold(),
        -1
    )


# ============================================================
# 5. BUILD FEATURE ROW
# ============================================================

def build_feature_row(candidate, vacancy):
    """
    Создаёт одну строку со всеми признаками модели.

    Отсутствующие числовые признаки заполняются нулями.
    Неизвестные категориальные значения кодируются -1.
    """

    model, feature_columns = load_model(MODEL_PATH)
    category_maps = load_maps()

    # Создаём строку в точности по feature_columns.
    row = pd.DataFrame(
        [[0.0] * len(feature_columns)],
        columns=feature_columns
    )

    # --------------------------------------------------------
    # CANDIDATE NUMERIC FEATURES
    # --------------------------------------------------------

    for input_name, feature_name in CANDIDATE_NUMERIC_FIELDS.items():

        if feature_name in row.columns:
            value = candidate.get(input_name)

            if value is not None:
                row.at[0, feature_name] = float(value)

    # --------------------------------------------------------
    # JOB NUMERIC FEATURES
    # --------------------------------------------------------

    for input_name, feature_name in JOB_NUMERIC_FIELDS.items():

        if feature_name in row.columns:
            value = vacancy.get(input_name)

            if value is not None:
                row.at[0, feature_name] = float(value)

    # --------------------------------------------------------
    # CATEGORICAL FEATURES
    # --------------------------------------------------------

    for input_name, feature_name in CANDIDATE_CATEGORICAL_FIELDS.items():

        if feature_name in row.columns:
            row.at[0, feature_name] = encode_category(
                feature_name,
                candidate.get(input_name),
                category_maps
            )

    for input_name, feature_name in JOB_CATEGORICAL_FIELDS.items():

        if feature_name in row.columns:
            row.at[0, feature_name] = encode_category(
                feature_name,
                vacancy.get(input_name),
                category_maps
            )

    # --------------------------------------------------------
    # PROFESSIONAL CATEGORY
    # --------------------------------------------------------

    category = safe_name(vacancy.get("category", ""))

    for item in PROFESSIONAL_CATEGORIES:

        feature_name = "job_category__" + safe_name(item)

        if feature_name in row.columns:
            row.at[0, feature_name] = int(
                category == safe_name(item)
            )

    if "job_category__known" in row.columns:
        row.at[0, "job_category__known"] = int(
            category in {
                safe_name(x) for x in PROFESSIONAL_CATEGORIES
            }
        )

    # --------------------------------------------------------
    # SKILLS MULTI-HOT FEATURES
    # --------------------------------------------------------

    candidate_sets = {}
    job_sets = {}

    for input_name, prefix in CANDIDATE_SKILL_GROUPS.items():

        values = parse_list(candidate.get(input_name))
        candidate_sets[input_name] = values

        for skill in values:

            feature_name = f"{prefix}__{safe_name(skill)}"

            if feature_name in row.columns:
                row.at[0, feature_name] = 1

    for input_name, prefix in JOB_SKILL_GROUPS.items():

        values = parse_list(vacancy.get(input_name))
        job_sets[input_name] = values

        for skill in values:

            feature_name = f"{prefix}__{safe_name(skill)}"

            if feature_name in row.columns:
                row.at[0, feature_name] = 1

    # --------------------------------------------------------
    # MATCHING FEATURES
    # --------------------------------------------------------

    total_match = 0
    total_required = 0

    for label, (candidate_prefix, job_prefix, input_name) in MATCH_GROUPS.items():

        c_values = parse_list(candidate.get(input_name))
        j_values = parse_list(vacancy.get(input_name))

        matched = len(c_values & j_values)
        required = len(j_values)

        total_match += matched
        total_required += required

        count_name = f"match_{label}_count"
        ratio_name = f"match_{label}_ratio"
        requirements_name = f"match_{label}_has_requirements"

        if count_name in row.columns:
            row.at[0, count_name] = matched

        if ratio_name in row.columns:
            row.at[0, ratio_name] = (
                matched / required if required else 0
            )

        if requirements_name in row.columns:
            row.at[0, requirements_name] = int(required > 0)

    if "match_total_count" in row.columns:
        row.at[0, "match_total_count"] = total_match

    if "match_ratio" in row.columns:
        row.at[0, "match_ratio"] = (
            total_match / total_required
            if total_required else 0
        )

    if "match_has_requirements" in row.columns:
        row.at[0, "match_has_requirements"] = int(
            total_required > 0
        )

    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    row = row.apply(pd.to_numeric, errors="coerce")

    if row.isna().any().any():
        missing = row.columns[row.isna().any()].tolist()

        raise ValueError(
            f"Некорректные значения признаков: {missing[:20]}"
        )

    return row


# ============================================================
# 6. MAIN PREDICTION FUNCTION
# ============================================================

def predict_candidate(candidate, vacancy):
    """
    Возвращает вероятность приглашения на интервью.

    candidate: dict с характеристиками кандидата.
    vacancy: dict с характеристиками вакансии.

    Результат: float от 0 до 1.
    """

    feature_row = build_feature_row(candidate, vacancy)

    probability = predict_interview_probability(
        feature_row,
        model_path=MODEL_PATH
    )

    return probability


# ============================================================
# 7. AVAILABLE FEATURES
# ============================================================

def show_available_features():
    """Показывает навыки, доступные в обученной модели."""

    _, feature_columns = load_model(MODEL_PATH)

    groups = {
        "Навыки кандидата": "candidate_skills__",
        "Hard skills кандидата": "candidate_llm_hard_skills__",
        "Soft skills кандидата": "candidate_llm_soft_skills__",
        "Языки программирования кандидата":
            "candidate_llm_programming_languages__",
        "Технологии кандидата":
            "candidate_llm_tools_technologies__",
        "Навыки вакансии": "job_skills__",
        "Hard skills вакансии": "job_llm_hard_skills__",
        "Языки программирования вакансии":
            "job_llm_programming_languages__",
        "Технологии вакансии":
            "job_llm_tools_technologies__",
    }

    for title, prefix in groups.items():

        values = sorted({
            col[len(prefix):]
            for col in feature_columns
            if col.startswith(prefix)
        })

        print("\n" + "=" * 50)
        print(title)
        print("=" * 50)

        print(", ".join(values) if values else "Нет доступных признаков")


# ============================================================
# 8. PROFESSIONAL CATEGORIES
# ============================================================

def show_available_categories():

    print("\nДоступные направления вакансий:")

    for category in PROFESSIONAL_CATEGORIES:
        print("-", category)


if __name__ == "__main__":

    print("Candidate input module loaded.")

    show_available_categories()
    show_available_features()
