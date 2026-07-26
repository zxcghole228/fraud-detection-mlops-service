from pathlib import Path

import pandas as pd

from src.config import REQUIRED_COLUMNS


def load_input(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Входной файл не найден: {path}. "
            "Поместите test.csv в смонтированную директорию input."
        )

    try:
        data = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Не удалось прочитать CSV-файл {path}: {exc}") from exc

    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Во входном файле отсутствуют колонки: {missing}")

    if data.empty:
        raise ValueError("Входной test.csv не содержит строк.")

    return data[REQUIRED_COLUMNS].copy()
