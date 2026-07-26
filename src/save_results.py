from pathlib import Path

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import lightgbm as lgb


def save_submission(predictions: np.ndarray, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    submission = pd.DataFrame(
        {
            "index": np.arange(len(predictions), dtype="int64"),
            "prediction": predictions.astype("int8"),
        }
    )
    path = output_dir / "sample_submission.csv"
    submission.to_csv(path, index=False)
    return path


def save_feature_importances(model: lgb.Booster, output_dir: Path) -> Path:
    names = model.feature_name()
    gains = model.feature_importance(importance_type="gain").astype("float64")
    total = float(gains.sum())
    normalized = gains / total if total > 0 else gains
    order = np.argsort(normalized)[::-1][:5]
    result = {names[index]: round(float(normalized[index]), 8) for index in order}
    path = output_dir / "feature_importances.json"
    with path.open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    return path


def save_score_distribution(
    scores: np.ndarray,
    threshold: float,
    output_dir: Path,
) -> Path:
    path = output_dir / "prediction_distribution.png"
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.hist(scores, bins=80, density=True, alpha=0.8)
    axis.axvline(threshold, linestyle="--", linewidth=2, label=f"Порог = {threshold:.4f}")
    axis.set_title("Плотность распределения предсказанных fraud-score")
    axis.set_xlabel("Вероятность мошеннической транзакции")
    axis.set_ylabel("Плотность")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path
