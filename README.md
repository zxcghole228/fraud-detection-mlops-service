# Сервис детекции мошеннических транзакций

Учебный MLOps-проект для соревнования МТС 2025 года. Сервис принимает `test.csv`, выполняет препроцессинг и CPU-инференс модели LightGBM, а затем сохраняет результат в формате соревнования.

## Результаты работы контейнера

После успешного запуска в директории `output` появятся три файла:

- `sample_submission.csv` — бинарные предсказания в колонках `index` и `prediction`;
- `feature_importances.json` — пять наиболее важных признаков модели;
- `prediction_distribution.png` — плотность распределения fraud-score с отмеченным порогом классификации.

## Модель

Используется `LightGBMClassifier`. Модель обучена заранее и внутри контейнера выполняет только inference на CPU.

Основные группы признаков:

- час, день недели, месяц, признак ночной транзакции;
- сумма операции и её логарифм;
- расстояние между клиентом и торговой точкой по формуле гаверсинуса;
- продавец, категория покупки, город, штат, профессия и данные клиента;
- частотные признаки категорий;
- географические разности координат.

Из-за сильного дисбаланса классов решение использует не стандартный порог `0.5`, а порог, подобранный на стратифицированной отложенной выборке по максимальному F1-score.

Локальная валидация текущего артефакта:

- F1-score: `0.823109`;
- Average Precision: `0.876128`;
- порог классификации: `0.296659`;
- число деревьев после early stopping: `214`.

## Структура проекта

```text
.
├── artifacts/
│   ├── model.txt
│   ├── preprocessor.joblib
│   └── threshold.json
├── input/
├── output/
├── src/
│   ├── load_data.py
│   ├── preprocess.py
│   ├── score.py
│   ├── save_results.py
│   └── main.py
├── training/
│   └── train_model.py
├── tests/
│   └── test_preprocess.py
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

Этапы загрузки, препроцессинга, скоринга и сохранения результата реализованы отдельными модулями.

## Быстрый запуск через Docker

### 1. Клонирование репозитория

```bash
git clone <ССЫЛКА_НА_РЕПОЗИТОРИЙ>
cd fraud_detection_mlops_service
```

### 2. Подготовка входного файла

Поместите файл соревнования в директорию `input` под именем:

```text
input/test.csv
```

Во входном CSV должны присутствовать колонки:

```text
transaction_time, merch, cat_id, amount, name_1, name_2, gender,
street, one_city, us_state, post_code, lat, lon, population_city,
jobs, merchant_lat, merchant_lon
```

### 3. Сборка Docker image

```bash
docker build -t fraud-scoring .
```

### 4. Запуск в Linux или macOS

```bash
docker run --rm \
  -v "$(pwd)/input:/app/input" \
  -v "$(pwd)/output:/app/output" \
  fraud-scoring
```

### 5. Запуск в Windows PowerShell

```powershell
docker run --rm `
  -v "${PWD}/input:/app/input" `
  -v "${PWD}/output:/app/output" `
  fraud-scoring
```

### Альтернативный запуск через Docker Compose

```bash
docker compose run --rm fraud-scoring
```

## Ожидаемый лог

```text
1/4 Загрузка входного файла: /app/input/test.csv
2/4 Препроцессинг данных
3/4 Скоринг моделью
4/4 Сохранение результатов
Создано: /app/output/sample_submission.csv
Создано: /app/output/feature_importances.json
Создано: /app/output/prediction_distribution.png
```

## Формат submission

```csv
index,prediction
0,0
1,1
2,0
```

`prediction` принимает только значения `0` и `1`.

## Локальный запуск без Docker

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp /path/to/test.csv input/test.csv
python -m src.main
```

В Windows активация окружения выполняется командой:

```powershell
.venv\Scripts\Activate.ps1
```

## Повторное обучение модели

Обучение не выполняется при запуске сервиса. Для пересоздания артефактов отдельно запустите:

```bash
pip install -r requirements.txt
python training/train_model.py --train /path/to/train.csv
```

Скрипт:

1. создаёт стратифицированную отложенную выборку;
2. обучает LightGBM с early stopping;
3. подбирает порог, максимизирующий F1-score;
4. переобучает модель на полном train;
5. сохраняет модель, параметры препроцессинга и порог в `artifacts`.

## Тестирование

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Обработка ошибок

Сервис завершится с понятным сообщением, если:

- `input/test.csv` отсутствует или пуст;
- отсутствуют обязательные колонки;
- `transaction_time` не преобразуется в дату;
- схема признаков не совпадает с обучающей;
- модель возвращает `NaN` или бесконечные значения.
