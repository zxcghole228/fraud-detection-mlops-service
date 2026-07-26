from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
INPUT_PATH = APP_DIR / "input" / "test.csv"
OUTPUT_DIR = APP_DIR / "output"
MODEL_PATH = APP_DIR / "artifacts" / "model.txt"
PREPROCESSOR_PATH = APP_DIR / "artifacts" / "preprocessor.joblib"
THRESHOLD_PATH = APP_DIR / "artifacts" / "threshold.json"

REQUIRED_COLUMNS = [
    "transaction_time",
    "merch",
    "cat_id",
    "amount",
    "name_1",
    "name_2",
    "gender",
    "street",
    "one_city",
    "us_state",
    "post_code",
    "lat",
    "lon",
    "population_city",
    "jobs",
    "merchant_lat",
    "merchant_lon",
]
