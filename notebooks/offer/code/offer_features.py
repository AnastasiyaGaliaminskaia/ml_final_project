"""Признаки соответствия кандидата и вакансии для модели оффера JTH.

На вход подаётся таблица из ``assemble_candidate_job_data`` / ``prepare_split_data``.
Функция ``build_offer_features`` возвращает только признаки: без идентификаторов,
таргета, дат и результатов этапов отбора. Кодировщики обучаются отдельно на train.

Доступны два набора: basic (первичные характеристики) и extended
(дополнительные признаки LLM-разметки). Исторических снимков профилей нет;
расширенный набор используется только как отдельная гипотеза для сравнения.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROFILE_FIELDS = (
    "candidate_skills", "job_skills",
    "candidate_expertise_area", "job_expertise_area",
    "candidate_job_category", "job_job_category",
    "candidate_contract_type", "job_contract_type",
    "candidate_years_experience", "job_years_experience",
)

NUMERIC_FEATURES = (
    "candidate_skill_count", "job_skill_count", "matching_skill_count",
    "job_skill_coverage", "candidate_skill_coverage", "skill_jaccard",
    "candidate_skills_known", "job_skills_known", "skills_both_known",
    "expertise_overlap", "expertise_jaccard", "expertise_both_known",
    "job_category_overlap", "job_category_both_known",
    "contract_type_overlap", "contract_type_both_known",
    "candidate_experience_min", "job_experience_min", "experience_gap_min",
    "experience_shortfall_min", "candidate_experience_known", "job_experience_known",
    "experience_both_known",
)

CATEGORICAL_FEATURES = (
    "candidate_main_expertise", "job_main_expertise",
    "candidate_main_category", "job_main_category",
    "candidate_main_contract", "job_main_contract",
)

ALL_FEATURES = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)

# Указанные поля извлечены из профилей LLM, а не из этапов отбора.
# Наличие данных в CSV не доказывает их доступность на дату заявки.
_LLM_SET_FIELDS = (
    ("hard_skills", "candidate_llm_hard_skills", "job_llm_hard_skills"),
    ("programming_languages", "candidate_llm_programming_languages", "job_llm_programming_languages"),
    ("tools_technologies", "candidate_llm_tools_technologies", "job_llm_tools_technologies"),
    ("soft_skills", "candidate_llm_soft_skills", "job_llm_soft_skills"),
    ("industry_domains", "candidate_llm_industry_domains", "job_llm_industry_domains"),
    ("spoken_languages", "candidate_llm_languages_spoken", "job_llm_required_languages_spoken"),
)
_LLM_SINGLE_FIELDS = (
    "candidate_llm_seniority_level", "job_llm_seniority_level",
    "candidate_llm_highest_diploma", "job_llm_required_lowest_diploma",
    "candidate_llm_management_experience", "job_llm_required_management_experience",
)
EXTENDED_PROFILE_FIELDS = tuple(field for _, left, right in _LLM_SET_FIELDS for field in (left, right)) + _LLM_SINGLE_FIELDS

_SET_METRICS = ("candidate_count", "job_count", "overlap_count", "job_coverage", "jaccard", "both_known")
EXTENDED_NUMERIC_FEATURES = (
    *(f"{name}_{suffix}" for name, _, _ in _LLM_SET_FIELDS for suffix in _SET_METRICS),
    "candidate_seniority_rank", "job_seniority_rank", "seniority_gap", "seniority_shortfall", "seniority_both_known",
    "candidate_diploma_rank", "job_diploma_rank", "diploma_shortfall", "diploma_requirement_met", "diploma_both_known",
    "candidate_management_experience", "job_management_required", "management_requirement_met", "management_both_known",
)
EXTENDED_CATEGORICAL_FEATURES: tuple[str, ...] = ()
EXTENDED_ALL_FEATURES = (*NUMERIC_FEATURES, *EXTENDED_NUMERIC_FEATURES, *CATEGORICAL_FEATURES, *EXTENDED_CATEGORICAL_FEATURES)

_SENIORITY_RANK = {"intern": 0.0, "junior": 1.0, "mid": 2.0, "senior": 3.0}
_DIPLOMA_RANK = {"high school": 0.0, "bachelor": 1.0, "master": 2.0, "mba": 2.0, "phd": 3.0}


def get_feature_columns(feature_set: str = "basic") -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Возвращает фиксированную схему для выбранного набора признаков."""
    if feature_set == "basic":
        return NUMERIC_FEATURES, CATEGORICAL_FEATURES
    if feature_set == "extended":
        return (*NUMERIC_FEATURES, *EXTENDED_NUMERIC_FEATURES), (*CATEGORICAL_FEATURES, *EXTENDED_CATEGORICAL_FEATURES)
    raise ValueError("feature_set должен быть 'basic' или 'extended'")

# Метки подавления редких категорий не являются навыками/профессиями.
_REDACTED = {"_rare_skill_", "_rare_job_category_", "_rare_expertise_area_", "_rare_"}
_EXPERIENCE_MIN = {"0-2 years": 0.0, "3-6 years": 3.0, "+6 years": 6.0}


def _labels(value: object) -> set[str]:
    """Нормализует строку с разделителем ';' в множество меток."""
    if pd.isna(value):
        return set()
    result = set()
    for item in str(value).split(";"):
        item = item.strip().casefold()
        if item and item not in _REDACTED and not item.startswith("_rare_"):
            result.add(item)
    return result


def _primary(labels: set[str]) -> str | None:
    """Детерминированная основная категория без порядка строкового перечисления."""
    return min(labels) if labels else None


def _min_experience(value: object) -> float:
    """Нижняя граница заявленной категории лет опыта, не точный опыт."""
    if pd.isna(value):
        return np.nan
    normalized = str(value).strip().lower()
    if normalized in _EXPERIENCE_MIN:
        return _EXPERIENCE_MIN[normalized]
    return np.nan


def _set_metrics(
    left: pd.Series, right: pd.Series
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Число элементов, пересечение и доли с индикаторами доступности."""
    left_size, right_size, intersection, jaccard, left_share, right_share = ([] for _ in range(6))
    for lval, rval in zip(left, right):
        lset = _labels(lval)
        rset = _labels(rval)
        shared = len(lset & rset)
        union = len(lset | rset)
        left_size.append(len(lset))
        right_size.append(len(rset))
        intersection.append(shared)
        jaccard.append(shared / union if union else np.nan)
        left_share.append(shared / len(lset) if lset else np.nan)
        right_share.append(shared / len(rset) if rset else np.nan)
    return tuple(np.asarray(v, dtype=float) for v in (
        left_size, right_size, intersection, jaccard, left_share, right_share
    ))


def _overlap_and_primary(left: pd.Series, right: pd.Series):
    overlapping, jaccards, known, first_left, first_right = ([] for _ in range(5))
    for lval, rval in zip(left, right):
        lset = _labels(lval)
        rset = _labels(rval)
        both = bool(lset and rset)
        overlapping.append(float(bool(lset & rset)) if both else np.nan)
        jaccards.append(len(lset & rset) / len(lset | rset) if both else np.nan)
        known.append(int(both))
        first_left.append(_primary(lset))
        first_right.append(_primary(rset))
    return overlapping, jaccards, known, first_left, first_right


def _label_rank(value: object, mapping: dict[str, float]) -> float:
    if pd.isna(value):
        return np.nan
    return mapping.get(str(value).strip().casefold(), np.nan)


def _boolean_value(value: object) -> float:
    """Различает True, False и отсутствие значения без bool(np.nan)."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    normalized = str(value).strip().casefold()
    if normalized in ("true", "1", "yes"):
        return 1.0
    if normalized in ("false", "0", "no"):
        return 0.0
    return np.nan


def _add_extended_features(result: pd.DataFrame, data: pd.DataFrame) -> None:
    """Добавляет сопоставление LLM-признаков, не используя исходы отбора."""
    for prefix, candidate_field, job_field in _LLM_SET_FIELDS:
        csize, jsize, matched, jaccard, _, job_share = _set_metrics(
            data[candidate_field], data[job_field]
        )
        both = (csize > 0) & (jsize > 0)
        result[f"{prefix}_candidate_count"] = csize
        result[f"{prefix}_job_count"] = jsize
        result[f"{prefix}_overlap_count"] = np.where(both, matched, np.nan)
        result[f"{prefix}_job_coverage"] = np.where(both, job_share, np.nan)
        result[f"{prefix}_jaccard"] = np.where(both, jaccard, np.nan)
        result[f"{prefix}_both_known"] = both.astype('int8')

    candidate_level = data["candidate_llm_seniority_level"].map(
        lambda x: _label_rank(x, _SENIORITY_RANK)
    )
    job_level = data["job_llm_seniority_level"].map(
        lambda x: _label_rank(x, _SENIORITY_RANK)
    )
    known_level = candidate_level.notna() & job_level.notna()
    result["candidate_seniority_rank"] = candidate_level
    result["job_seniority_rank"] = job_level
    result["seniority_gap"] = (candidate_level - job_level).where(known_level)
    result["seniority_shortfall"] = (job_level - candidate_level).clip(lower=0).where(known_level)
    result["seniority_both_known"] = known_level.astype('int8')

    candidate_degree = data["candidate_llm_highest_diploma"].map(
        lambda x: _label_rank(x, _DIPLOMA_RANK)
    )
    job_degree = data["job_llm_required_lowest_diploma"].map(
        lambda x: _label_rank(x, _DIPLOMA_RANK)
    )
    known_degree = candidate_degree.notna() & job_degree.notna()
    result["candidate_diploma_rank"] = candidate_degree
    result["job_diploma_rank"] = job_degree
    result["diploma_shortfall"] = (job_degree - candidate_degree).clip(lower=0).where(known_degree)
    result["diploma_requirement_met"] = (candidate_degree >= job_degree).astype(float).where(known_degree)
    result["diploma_both_known"] = known_degree.astype('int8')

    candidate_manager = data["candidate_llm_management_experience"].map(_boolean_value)
    job_manager = data["job_llm_required_management_experience"].map(_boolean_value)
    known_manager = candidate_manager.notna() & job_manager.notna()
    result["candidate_management_experience"] = candidate_manager
    result["job_management_required"] = job_manager
    result["management_requirement_met"] = ((job_manager == 0) | (candidate_manager == 1)).astype(float).where(known_manager)
    result["management_both_known"] = known_manager.astype('int8')


def build_offer_features(data: pd.DataFrame, *, feature_set: str = "basic") -> pd.DataFrame:
    """Создаёт компактные признаки совпадения из объединённых сырых профилей.

    Пропущенные соотношения остаются NaN; отдельные индикаторы показывают,
    имелись ли исходные значения. Функция не обучается на данных и не меняет
    входную таблицу. Выходные признаки имеют тот же индекс и порядок строк.
    """
    numeric_columns, categorical_columns = get_feature_columns(feature_set)
    required_fields = set(PROFILE_FIELDS)
    if feature_set == "extended":
        required_fields.update(EXTENDED_PROFILE_FIELDS)
    missing = sorted(required_fields - set(data.columns))
    if missing:
        raise ValueError(f"Нет полей профилей для признаков: {missing}")
    if not data.index.is_unique:
        raise ValueError("Индекс входной таблицы должен быть уникальным")

    result = pd.DataFrame(index=data.index)
    csize, jsize, intersect, jac, cshare, jshare = _set_metrics(
        data["candidate_skills"], data["job_skills"]
    )
    result["candidate_skill_count"] = csize
    result["job_skill_count"] = jsize
    result["matching_skill_count"] = intersect
    result["job_skill_coverage"] = jshare
    result["candidate_skill_coverage"] = cshare
    result["skill_jaccard"] = jac
    result["candidate_skills_known"] = (csize > 0).astype("int8")
    result["job_skills_known"] = (jsize > 0).astype("int8")
    result["skills_both_known"] = ((csize > 0) & (jsize > 0)).astype("int8")

    for prefix, left, right, main_left, main_right in (
        ("expertise", "candidate_expertise_area", "job_expertise_area",
         "candidate_main_expertise", "job_main_expertise"),
        ("job_category", "candidate_job_category", "job_job_category",
         "candidate_main_category", "job_main_category"),
        ("contract_type", "candidate_contract_type", "job_contract_type",
         "candidate_main_contract", "job_main_contract"),
    ):
        overlaps, jaccards, known, first_left, first_right = _overlap_and_primary(
            data[left], data[right]
        )
        result[f"{prefix}_overlap"] = overlaps
        result[f"{prefix}_both_known"] = known
        if prefix == "expertise":
            result["expertise_jaccard"] = jaccards
        result[main_left] = pd.Series(first_left, index=data.index, dtype="object").where(pd.notna(first_left), np.nan)
        result[main_right] = pd.Series(first_right, index=data.index, dtype="object").where(pd.notna(first_right), np.nan)

    candidate_exp = data["candidate_years_experience"].map(_min_experience)
    job_exp = data["job_years_experience"].map(_min_experience)
    both_exp = candidate_exp.notna() & job_exp.notna()
    result["candidate_experience_min"] = candidate_exp.astype(float)
    result["job_experience_min"] = job_exp.astype(float)
    result["experience_gap_min"] = (candidate_exp - job_exp).where(both_exp)
    result["experience_shortfall_min"] = (job_exp - candidate_exp).clip(lower=0).where(both_exp)
    result["candidate_experience_known"] = candidate_exp.notna().astype("int8")
    result["job_experience_known"] = job_exp.notna().astype("int8")
    result["experience_both_known"] = both_exp.astype("int8")

    if feature_set == "extended":
        _add_extended_features(result, data)
    expected = (*numeric_columns, *categorical_columns)
    if set(result.columns) != set(expected):
        raise RuntimeError("Набор сформированных признаков не совпадает с объявленной схемой")
    result = result.loc[:, list(expected)]
    if any((col.endswith("_id") or col.endswith("_date") or "target" in col
            or "interview" in col or "offer" in col) for col in result.columns):
        raise RuntimeError("В матрицу попало служебное или целевое поле")
    return result


def make_offer_preprocessor(min_category_frequency: int = 50, *, feature_set: str = "basic") -> Pipeline:
    """Создаёт обучаемый конвейер; fit разрешён только на обучающей выборке.

    Числовые NaN заменяются константой 0 при наличии отдельных признаков
    заполненности, категории 'пропуск' выделяются явно, редкие категории
    группируются внутри OneHotEncoder на train; признаки с нулевой
    дисперсией в train не попадают в итоговую матрицу.
    """
    if min_category_frequency < 1:
        raise ValueError("min_category_frequency должно быть положительным")
    numeric_columns, categorical_columns = get_feature_columns(feature_set)
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=0.0, keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="__missing__", keep_empty_features=True)),
        ("onehot", OneHotEncoder(
            handle_unknown="infrequent_if_exist", min_frequency=min_category_frequency,
            sparse_output=False, dtype=np.float32,
        )),
    ])
    encoder = ColumnTransformer(
        [("num", numeric, list(numeric_columns)),
         ("cat", categorical, list(categorical_columns))],
        remainder="drop", sparse_threshold=0,
    )
    return Pipeline([
        ("encode", encoder),
        ("drop_train_constant", VarianceThreshold(threshold=0.0)),
    ])
