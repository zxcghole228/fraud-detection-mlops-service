from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd

BASE_CATEGORICAL_COLUMNS = [
    "merch",
    "cat_id",
    "name_1",
    "name_2",
    "gender",
    "street",
    "one_city",
    "us_state",
    "post_code",
    "jobs",
]

NUMERIC_COLUMNS = [
    "amount",
    "lat",
    "lon",
    "population_city",
    "merchant_lat",
    "merchant_lon",
]


def _as_text(series: pd.Series) -> pd.Series:
    return series.fillna("__MISSING__").astype(str)


def _customer_id(data: pd.DataFrame) -> pd.Series:
    return (
        _as_text(data["name_1"])
        + "|"
        + _as_text(data["name_2"])
        + "|"
        + _as_text(data["street"])
    )


def fit_preprocessor(data: pd.DataFrame) -> dict[str, Any]:
    prepared = data.copy()
    prepared["customer_id"] = _customer_id(prepared)
    categorical_columns = BASE_CATEGORICAL_COLUMNS + ["customer_id"]

    category_maps: dict[str, dict[str, int]] = {}
    frequency_maps: dict[str, dict[str, int]] = {}

    for column in categorical_columns:
        values = _as_text(prepared[column])
        categories = sorted(values.unique().tolist())
        category_maps[column] = {value: index for index, value in enumerate(categories)}
        frequency_maps[column] = {
            str(key): int(value) for key, value in values.value_counts().items()
        }

    numeric_medians = {
        column: float(pd.to_numeric(prepared[column], errors="coerce").median())
        for column in NUMERIC_COLUMNS
    }

    metadata = {
        "categorical_columns": categorical_columns,
        "category_maps": category_maps,
        "frequency_maps": frequency_maps,
        "numeric_medians": numeric_medians,
        "categorical_features": categorical_columns + ["month", "hour", "dow"],
    }

    transformed = transform(prepared, metadata, validate_schema=False)
    metadata["feature_columns"] = transformed.columns.tolist()
    return metadata


def transform(
    data: pd.DataFrame,
    metadata: dict[str, Any],
    validate_schema: bool = True,
) -> pd.DataFrame:
    prepared = data.copy()
    prepared["customer_id"] = _customer_id(prepared)

    dt = pd.to_datetime(prepared["transaction_time"], errors="coerce")
    if dt.isna().any():
        bad_rows = dt[dt.isna()].index[:5].tolist()
        raise ValueError(
            "Не удалось преобразовать transaction_time в дату. "
            f"Примеры индексов ошибочных строк: {bad_rows}"
        )

    features = pd.DataFrame(index=prepared.index)
    features["year"] = dt.dt.year.astype("int16")
    features["month"] = dt.dt.month.astype("int8")
    features["day"] = dt.dt.day.astype("int8")
    features["hour"] = dt.dt.hour.astype("int8")
    features["minute"] = dt.dt.minute.astype("int8")
    features["dow"] = dt.dt.dayofweek.astype("int8")
    features["dayofyear"] = dt.dt.dayofyear.astype("int16")
    features["weekofyear"] = dt.dt.isocalendar().week.astype("int16").to_numpy()
    features["is_weekend"] = (dt.dt.dayofweek >= 5).astype("int8")
    features["is_night"] = ((dt.dt.hour >= 22) | (dt.dt.hour <= 3)).astype("int8")
    features["timestamp"] = (dt.astype("int64") // 10**9).astype("int64")

    numeric_values: dict[str, pd.Series] = {}
    for column in NUMERIC_COLUMNS:
        values = pd.to_numeric(prepared[column], errors="coerce")
        values = values.fillna(metadata["numeric_medians"][column]).astype("float32")
        numeric_values[column] = values
        features[column] = values

    features["log_amount"] = np.log1p(np.clip(numeric_values["amount"], 0, None)).astype("float32")
    features["log_population"] = np.log1p(
        np.clip(numeric_values["population_city"], 0, None)
    ).astype("float32")

    lat1 = np.radians(numeric_values["lat"].to_numpy(dtype="float64"))
    lon1 = np.radians(numeric_values["lon"].to_numpy(dtype="float64"))
    lat2 = np.radians(numeric_values["merchant_lat"].to_numpy(dtype="float64"))
    lon2 = np.radians(numeric_values["merchant_lon"].to_numpy(dtype="float64"))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    haversine = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    )
    features["distance_km"] = (
        6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(haversine, 0.0, 1.0)))
    ).astype("float32")
    features["lat_diff"] = (
        numeric_values["merchant_lat"] - numeric_values["lat"]
    ).astype("float32")
    features["lon_diff"] = (
        numeric_values["merchant_lon"] - numeric_values["lon"]
    ).astype("float32")

    for column in metadata["categorical_columns"]:
        values = _as_text(prepared[column])
        mapping = metadata["category_maps"][column]
        frequencies = metadata["frequency_maps"][column]
        features[column] = values.map(mapping).fillna(-1).astype("int32")
        features[f"{column}_freq"] = values.map(frequencies).fillna(0).astype("int32")

    if validate_schema:
        expected = metadata["feature_columns"]
        missing = [column for column in expected if column not in features.columns]
        extra = [column for column in features.columns if column not in expected]
        if missing or extra:
            raise ValueError(
                f"Схема признаков не совпала. Отсутствуют: {missing}; лишние: {extra}"
            )
        features = features[expected]

    if not np.isfinite(features.to_numpy(dtype="float64")).all():
        raise ValueError("После препроцессинга обнаружены NaN или бесконечные значения.")

    return features


def load_preprocessor(path: str) -> dict[str, Any]:
    return joblib.load(path)
