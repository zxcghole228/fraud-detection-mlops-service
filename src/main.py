from src.config import (
    INPUT_PATH,
    MODEL_PATH,
    OUTPUT_DIR,
    PREPROCESSOR_PATH,
    THRESHOLD_PATH,
)
from src.load_data import load_input
from src.preprocess import load_preprocessor, transform
from src.save_results import (
    save_feature_importances,
    save_score_distribution,
    save_submission,
)
from src.score import load_model, load_threshold, predict


def main() -> None:
    print(f"1/4 Загрузка входного файла: {INPUT_PATH}")
    data = load_input(INPUT_PATH)
    print(f"Загружено строк: {len(data):,}")

    print("2/4 Препроцессинг данных")
    metadata = load_preprocessor(str(PREPROCESSOR_PATH))
    features = transform(data, metadata)
    print(f"Сформировано признаков: {features.shape[1]}")

    print("3/4 Скоринг моделью")
    model = load_model(MODEL_PATH)
    threshold = load_threshold(THRESHOLD_PATH)
    scores, predictions = predict(model, features, threshold)
    print(
        f"Порог: {threshold:.6f}; "
        f"предсказано fraud: {int(predictions.sum()):,} "
        f"({predictions.mean():.4%})"
    )

    print("4/4 Сохранение результатов")
    submission_path = save_submission(predictions, OUTPUT_DIR)
    importance_path = save_feature_importances(model, OUTPUT_DIR)
    distribution_path = save_score_distribution(scores, threshold, OUTPUT_DIR)
    print(f"Создано: {submission_path}")
    print(f"Создано: {importance_path}")
    print(f"Создано: {distribution_path}")


if __name__ == "__main__":
    main()
