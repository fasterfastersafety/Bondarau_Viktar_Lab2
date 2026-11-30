"""
Сборка Pipeline: предобработка + модель в ОДНОМ объекте.

Итоговый объект принимает СЫРОЙ DataFrame (строки, как в CSV) и сразу возвращает прогноз в рублях:

    TransformedTargetRegressor           (цель: log(rent) при обучении, exp() при прогнозе)
      └─ Pipeline
           ├─ clean    : RentCleaner               типы, нормализация, предметные правила
           ├─ group_imp: GroupMedianImputer        (опционально) медиана living_area по rooms
           ├─ features : RentFeatureGenerator      новые признаки
           ├─ prep     : ColumnTransformer         (клиппер) + импьютер + масштабирование / one-hot
           └─ model    : регрессор (Ridge, kNN, дерево, ...)
"""
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from modules.transformers import (
    GroupMedianImputer,
    QuantileClipper,
    RentCleaner,
    RentFeatureGenerator,
)

BASE_NUMERIC = [
    "year_built", "floors_total", "floor", "rooms", "total_area", "living_area", "kitchen_area",
    "ceiling_height", "balcony", "metro_distance_m", "distance_to_center_km", "description_length",
    "owner_rating", "response_time_hours", "elevator", "appliances", "pets_allowed", "pub_day",
]
RATIO_NUMERIC = [
    "floor_rel", "is_first_floor", "is_last_floor", "living_share", "kitchen_share",
    "area_per_room", "is_studio", "is_highrise",
]
LOG_NUMERIC = ["log_total_area", "log_metro", "log_center"]
AGE_NUMERIC = ["house_age"]
ORDINAL_NUMERIC = ["renovation_level", "furniture_level", "parking_level"]
INTERACTION_NUMERIC = ["area_x_central", "area_x_renovation"]
AREA_FLAG_NUMERIC = ["is_area_sum_gt_total"]

CATEGORICAL_BASE = ["district", "house_type", "seller_type"]
ORDINAL_RAW_CATS = ["renovation", "furniture", "parking"]


def numeric_columns(features, group_impute_living=False):
    """Список числовых колонок для ColumnTransformer в зависимости от включённых опций."""
    cols = list(BASE_NUMERIC)
    if group_impute_living:
        cols.append("living_area_was_na")
    if features.add_ratios:
        cols += RATIO_NUMERIC
    if features.add_logs:
        cols += LOG_NUMERIC
    if features.add_age:
        cols += AGE_NUMERIC
    if features.add_ordinal:
        cols += ORDINAL_NUMERIC
    if features.add_interactions:
        cols += INTERACTION_NUMERIC
    if getattr(features, "add_area_flag", False):
        cols += AREA_FLAG_NUMERIC
    return cols


def categorical_columns(features):
    """Если порядковые коды выключены, кодируем renovation/furniture/parking через OneHot."""
    cols = list(CATEGORICAL_BASE)
    if not features.add_ordinal:
        cols += ORDINAL_RAW_CATS
    return cols


def build_preprocessor(
    features=None,
    clip=True,
    clip_q=(0.001, 0.999),
    scale=True,
    drop_numeric=(),
    cleaner=None,
    group_impute_living=False,
):
    """
    Собирает предобработку (без модели).

    Параметры
    ---------
    features            : RentFeatureGenerator — какие группы признаков создавать.
    clip                : обрезать выбросы по квантилям train (QuantileClipper).
    clip_q              : (q_low, q_high) для QuantileClipper; по умолчанию мягкие 0,1 % / 99,9 %.
    scale               : стандартизировать числовые признаки (нужно линейным моделям и kNN).
    drop_numeric        : числовые колонки, которые не передаём в модель (для проверок «с/без»).
    cleaner             : экземпляр RentCleaner (по умолчанию с проверкой согласованности площади).
    group_impute_living : заполнять пропуски living_area медианой train по rooms до расчёта долей.
    """
    features = features or RentFeatureGenerator()
    num_cols = [c for c in numeric_columns(features, group_impute_living) if c not in set(drop_numeric)]
    cat_cols = categorical_columns(features)

    num_steps = []
    if clip:
        num_steps.append(("clipper", QuantileClipper(q_low=clip_q[0], q_high=clip_q[1])))
    num_steps.append(("imputer", SimpleImputer(strategy="median", add_indicator=True)))
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(num_steps)

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    column_transformer = ColumnTransformer(
        transformers=[("num", numeric_pipe, num_cols), ("cat", categorical_pipe, cat_cols)],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    steps = [("clean", cleaner if cleaner is not None else RentCleaner())]
    if group_impute_living:
        steps.append(("group_imp", GroupMedianImputer(target_col="living_area", group_col="rooms", add_indicator=True)))
    steps += [("features", features), ("prep", column_transformer)]

    return Pipeline(steps).set_output(transform="pandas")


def build_model(regressor, preprocessor=None, log_target=True):
    """
    Предобработка + регрессор в одном объекте. При log_target=True учится на log(rent),
    а predict возвращает рубли (exp от прогноза).
    """
    pipe = Pipeline([
        ("preprocess", preprocessor if preprocessor is not None else build_preprocessor()),
        ("model", regressor),
    ])
    if log_target:
        return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp, check_inverse=False)
    return pipe