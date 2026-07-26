from pathlib import Path

import json
import lightgbm as lgb
import numpy as np
import pandas as pd


def load_model(model_path: Path) -> lgb.Booster:
    if not model_path.exists():
        raise FileNotFoundError(f"Файл модели не найден: {model_path}")
    return lgb.Booster(model_file=str(model_path))


def load_threshold(path: Path) -> float:
    if not path.exists():
        raise FileNotFoundError(f"Файл порога не найден: {path}")
    with path.open("r", encoding="utf-8") as file:
        threshold = float(json.load(file)["threshold"])
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"Некорректный порог классификации: {threshold}")
    return threshold


def predict(
    model: lgb.Booster,
    features: pd.DataFrame,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    scores = np.asarray(model.predict(features), dtype="float64")
    if scores.shape != (len(features),):
        raise ValueError(
            f"Модель вернула массив формы {scores.shape}, ожидалось {(len(features),)}"
        )
    if not np.isfinite(scores).all():
        raise ValueError("Модель вернула NaN или бесконечные значения.")
    predictions = (scores >= threshold).astype("int8")
    return scores, predictions
