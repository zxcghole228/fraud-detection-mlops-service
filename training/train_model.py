from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocess import fit_preprocessor, transform


def find_best_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    best_index = int(np.nanargmax(f1[:-1]))
    return float(thresholds[best_index]), float(f1[best_index])


def model_params(n_estimators: int) -> dict:
    return {
        "objective": "binary",
        "n_estimators": n_estimators,
        "learning_rate": 0.04,
        "num_leaves": 63,
        "min_child_samples": 50,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "n_jobs": -1,
        "random_state": 42,
        "verbosity": -1,
    }


def train(train_path: Path, artifacts_dir: Path) -> None:
    data = pd.read_csv(train_path)
    if "target" not in data.columns:
        raise ValueError("В train.csv отсутствует колонка target.")

    y = data.pop("target").astype("int8")
    metadata = fit_preprocessor(data)
    features = transform(data, metadata)

    train_index, valid_index = train_test_split(
        np.arange(len(data)),
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    x_train = features.iloc[train_index]
    x_valid = features.iloc[valid_index]
    y_train = y.iloc[train_index]
    y_valid = y.iloc[valid_index]

    validation_model = lgb.LGBMClassifier(**model_params(1200))
    validation_model.fit(
        x_train,
        y_train,
        categorical_feature=metadata["categorical_features"],
        eval_set=[(x_valid, y_valid)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(80, verbose=False)],
    )

    valid_scores = validation_model.predict_proba(x_valid)[:, 1]
    threshold, validation_f1 = find_best_threshold(y_valid.to_numpy(), valid_scores)
    validation_ap = average_precision_score(y_valid, valid_scores)
    best_iteration = int(validation_model.best_iteration_ or 300)

    print(f"Лучшее число деревьев: {best_iteration}", flush=True)
    print(f"Validation F1: {validation_f1:.6f}", flush=True)
    print(f"Validation Average Precision: {validation_ap:.6f}", flush=True)
    print(f"Порог классификации: {threshold:.6f}", flush=True)

    final_model = lgb.LGBMClassifier(**model_params(best_iteration))
    final_model.fit(
        features,
        y,
        categorical_feature=metadata["categorical_features"],
    )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    final_model.booster_.save_model(str(artifacts_dir / "model.txt"))
    joblib.dump(metadata, artifacts_dir / "preprocessor.joblib", compress=3)
    with (artifacts_dir / "threshold.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "threshold": threshold,
                "validation_f1": validation_f1,
                "validation_average_precision": validation_ap,
                "best_iteration": best_iteration,
                "random_state": 42,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    arguments = parser.parse_args()
    train(arguments.train, arguments.artifacts)
