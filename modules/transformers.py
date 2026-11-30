"""
Трансформеры для Pipeline.

Четыре класса:
  * RentCleaner          — «сырые строки -> типизированная таблица» + предметные правила очистки.
                           Ничего не учит по данным (stateless), поэтому безопасен до разбиения.
  * GroupMedianImputer   — заполнение пропусков медианой TRAIN по группам (например, living_area по rooms).
  * RentFeatureGenerator — конструирование признаков (stateless).
  * QuantileClipper      — обрезка (винзоризация) выбросов по границам, ВЫУЧЕННЫМ на train.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from modules import config
from modules.data_io import to_number

# Порядковые шкалы
RENOVATION_ORDER = {"без ремонта": 0, "косметический": 1, "евроремонт": 2, "дизайнерский": 3}
FURNITURE_ORDER = {"нет": 0, "частично": 1, "полностью": 2}
PARKING_ORDER = {"нет": 0, "открытая": 1, "подземная": 2}


def _to_object_nan(series):
    """string-колонку -> object, а пропуски pandas (pd.NA) -> обычный np.nan (его понимает sklearn)."""
    return series.astype(object).where(series.notna(), np.nan)


def _normalize_text(series):
    """Текстовую колонку -> нижний регистр, без пробелов по краям; пустое -> NaN."""
    s = series.astype("string").str.strip().str.lower()
    return _to_object_nan(s.mask(s == ""))


def _normalize_house_type(series):
    """
    24 написания («Панельный», «панельн.», «панельный дом», ...) -> 5 категорий.
    Смотрим на начало слова (основу): «панел», «кирпич», «монолит», «блочн», «дерев».
    Незнакомое написание станет NaN (дальше его заполнит импьютер), а не сломает пайплайн.
    """
    s = _normalize_text(series)
    out = pd.Series(np.nan, index=s.index, dtype=object)
    starts = s.fillna("").astype(str)
    for stem, canonical in config.HOUSE_TYPE_MAP.items():
        out[starts.str.startswith(stem)] = canonical
    return out


class RentCleaner(TransformerMixin, BaseEstimator):
    """
    Сырой DataFrame -> типизированная таблица признаков.

    Выполняет только детерминированный разбор форматов и исправление
    физических противоречий (stateless, без статистик по данным):
      1. убирает служебные колонки (id, дату как текст, целевую rent_rub и predict);
      2. приводит числа из формата «1 234,5» к float и переводит физически невозможные <= 0 / < 0 в NaN;
      3. «Да/Нет» -> 1/0;
      4. нормализует категории (регистр, пробелы, 24 написания типа дома -> 5);
      5. добавляет день публикации (pub_day) и день недели (pub_weekday);
      6. исправляет однозначные нарушения физической согласованности:
           * опечатка разрядности total_area (×10): если total_area / living_area > area_ratio_limit
             ИЛИ total_area / max(rooms, 1) > area_per_room_limit -> делим на 10;
           * кухня у студии (rooms=0) не указана -> 0;
           * кухня = 0 при rooms > 0 (скрытый пропуск) -> NaN;
           * этаж больше этажности дома -> NaN;
           * жилая площадь >= общей -> NaN.
    """

    def __init__(self, area_ratio_limit=3.0, area_per_room_limit=100.0):
        self.area_ratio_limit = area_ratio_limit
        self.area_per_room_limit = area_per_room_limit

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.feature_names_out_ = np.asarray(self._output_columns(), dtype=object)
        return self

    @staticmethod
    def _output_columns():
        return (
            config.NUMERIC_RAW
            + config.BINARY_RAW
            + config.CATEGORICAL_RAW
            + ["pub_day", "pub_weekday"]
        )

    def transform(self, X):
        check_is_fitted(self)
        X = pd.DataFrame(X)
        out = pd.DataFrame(index=X.index)

        for col in config.NUMERIC_RAW:
            out[col] = to_number(X[col])

        for col in ("total_area", "living_area", "floors_total", "floor"):
            out.loc[out[col] <= 0, col] = np.nan

        for col in ("kitchen_area", "metro_distance_m", "distance_to_center_km"):
            out.loc[out[col] < 0, col] = np.nan

        for col in config.BINARY_RAW:
            out[col] = (
                X[col].astype("string").str.strip().str.lower()
                .map({"да": 1.0, "нет": 0.0}).astype(float)
            )

        for col in config.CATEGORICAL_RAW:
            out[col] = _normalize_house_type(X[col]) if col == "house_type" else _normalize_text(X[col])
        d = X["district"].astype("string").str.strip()
        out["district"] = _to_object_nan(d.mask(d == ""))  # регистр района сохраняем

        dates = pd.to_datetime(X[config.DATE_COL], format="%d.%m.%Y", errors="coerce")
        out["pub_day"] = (dates - pd.Timestamp("2026-09-01")).dt.days.astype(float)
        out["pub_weekday"] = dates.dt.weekday.astype(float)

        typo = pd.Series(False, index=out.index)
        if self.area_ratio_limit is not None:
            valid_living = out["living_area"] > 0
            typo |= valid_living & ((out["total_area"] / out["living_area"]) > self.area_ratio_limit)
        if self.area_per_room_limit is not None:
            typo |= (out["total_area"] / out["rooms"].clip(lower=1)) > self.area_per_room_limit
        out.loc[typo, "total_area"] = out.loc[typo, "total_area"] / 10.0

        studio = out["rooms"] == 0
        out.loc[studio & out["kitchen_area"].isna(), "kitchen_area"] = 0.0
        out.loc[(~studio) & (out["kitchen_area"] == 0), "kitchen_area"] = np.nan

        out.loc[out["floor"] > out["floors_total"], "floor"] = np.nan
        out.loc[out["living_area"] >= out["total_area"], "living_area"] = np.nan
        return out

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        return self.feature_names_out_


class RentFeatureGenerator(TransformerMixin, BaseEstimator):
    """
    Конструирование признаков из очищенной таблицы (stateless: статистик по данным не считает).

    Параметры включают/выключают группы признаков — это позволяет сравнивать варианты
    в GridSearchCV и честно показать, что дала каждая группа.

    Группы признаков:
      * add_ratios       : доли и «этажность» — floor_rel, is_first_floor, is_last_floor, living_share,
                           kitchen_share, area_per_room, is_studio, is_highrise;
      * add_logs         : log1p от площади и расстояний (цены растут мультипликативно, а расстояния
                           влияют «затухающе» — логарифм линеаризует эти связи);
      * add_age          : возраст дома (2026 − год постройки). По умолчанию ВЫКЛЮЧЕН: это линейная функция
                           year_built, для моделей на масштабированных признаках он ничего не добавляет;
      * add_ordinal      : числовые порядковые коды ремонта, мебели, парковки;
      * add_interactions : произведения «площадь × центральность» и «ремонт × площадь»
                           (используются на итерации улучшения в ноутбуке 04);
      * add_area_flag    : бинарный флаг living_area + kitchen_area > total_area (проверяется в ноутбуке 02).
    """

    def __init__(
        self,
        add_ratios=True,
        add_logs=True,
        add_age=False,
        add_ordinal=False,
        add_interactions=False,
        add_area_flag=False,
    ):
        self.add_ratios = add_ratios
        self.add_logs = add_logs
        self.add_age = add_age
        self.add_ordinal = add_ordinal
        self.add_interactions = add_interactions
        self.add_area_flag = add_area_flag

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def new_columns(self):
        cols = []
        if self.add_ratios:
            cols += [
                "floor_rel", "is_first_floor", "is_last_floor", "living_share",
                "kitchen_share", "area_per_room", "is_studio", "is_highrise",
            ]
        if self.add_logs:
            cols += ["log_total_area", "log_metro", "log_center"]
        if self.add_age:
            cols += ["house_age"]
        if self.add_ordinal:
            cols += ["renovation_level", "furniture_level", "parking_level"]
        if self.add_interactions:
            cols += ["area_x_central", "area_x_renovation"]
        if self.add_area_flag:
            cols += ["is_area_sum_gt_total"]
        return cols

    def transform(self, X):
        check_is_fitted(self)
        X = pd.DataFrame(X).copy()
        if self.add_ratios:
            X["floor_rel"] = X["floor"] / X["floors_total"]
            X["is_first_floor"] = (X["floor"] == 1).astype(float).where(X["floor"].notna())
            X["is_last_floor"] = (X["floor"] == X["floors_total"]).astype(float).where(X["floor"].notna())
            X["living_share"] = X["living_area"] / X["total_area"]
            X["kitchen_share"] = X["kitchen_area"] / X["total_area"]
            X["area_per_room"] = X["total_area"] / X["rooms"].clip(lower=1)
            X["is_studio"] = (X["rooms"] == 0).astype(float)
            X["is_highrise"] = (X["floors_total"] >= 10).astype(float)
        if self.add_logs:
            X["log_total_area"] = np.log1p(X["total_area"])
            X["log_metro"] = np.log1p(X["metro_distance_m"])
            X["log_center"] = np.log1p(X["distance_to_center_km"])
        if self.add_age:
            X["house_age"] = config.REFERENCE_YEAR - X["year_built"]
        if self.add_ordinal:
            X["renovation_level"] = X["renovation"].map(RENOVATION_ORDER).astype(float)
            X["furniture_level"] = X["furniture"].map(FURNITURE_ORDER).astype(float)
            X["parking_level"] = X["parking"].map(PARKING_ORDER).astype(float)
        if self.add_interactions:
            X["area_x_central"] = np.log1p(X["total_area"]) / (1.0 + X["distance_to_center_km"])
            X["area_x_renovation"] = np.log1p(X["total_area"]) * X["renovation"].map(RENOVATION_ORDER).astype(float)
        if self.add_area_flag:
            obs = ~X["living_area_was_na"].astype(bool) if "living_area_was_na" in X.columns else True
            X["is_area_sum_gt_total"] = (
                obs & ((X["living_area"] + X["kitchen_area"]) > X["total_area"])
            ).fillna(False).astype(float)
        return X

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        return np.asarray(list(self.feature_names_in_) + self.new_columns(), dtype=object)


class QuantileClipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """
    Винзоризация: значения за пределами [q_low, q_high] квантилей TRAIN заменяются на границы.

    ГРАНИЦЫ ВЫУЧИВАЮТСЯ В fit (только по обучающей части) и потом без изменений применяются
    к validation, к тесту и к новым данным — это и есть «отсутствие утечки».
    NaN не трогаем (их заполняет импьютер, который стоит после клиппера).
    """

    def __init__(self, q_low=0.001, q_high=0.999):
        self.q_low = q_low
        self.q_high = q_high

    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(X, self.q_low, axis=0)
        self.upper_ = np.nanquantile(X, self.q_high, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self)
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)


class GroupMedianImputer(TransformerMixin, BaseEstimator):
    """
    Заполняет пропуски в `target_col` медианой TRAIN по группам `group_col`
    (если группа не встречалась на train -> общая медиана TRAIN).
    """

    def __init__(self, target_col="living_area", group_col="rooms", add_indicator=True):
        self.target_col = target_col
        self.group_col = group_col
        self.add_indicator = add_indicator

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.group_medians_ = X.groupby(self.group_col)[self.target_col].median().to_dict()
        self.global_median_ = float(X[self.target_col].median())
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = pd.DataFrame(X).copy()
        na_mask = X[self.target_col].isna()
        if self.add_indicator:
            X[f"{self.target_col}_was_na"] = na_mask.astype(float)
        fill_vals = X[self.group_col].map(self.group_medians_).fillna(self.global_median_)
        X.loc[na_mask, self.target_col] = fill_vals.loc[na_mask]
        return X

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        cols = list(self.feature_names_in_)
        if self.add_indicator:
            cols.append(f"{self.target_col}_was_na")
        return np.asarray(cols, dtype=object)