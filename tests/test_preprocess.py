import joblib
import pandas as pd

from src.preprocess import transform


def test_preprocessing_returns_expected_schema():
    metadata = joblib.load("artifacts/preprocessor.joblib")
    row = pd.DataFrame(
        [
            {
                "transaction_time": "2020-01-01 23:30",
                "merch": "unknown_merchant",
                "cat_id": "shopping_net",
                "amount": 350.0,
                "name_1": "Test",
                "name_2": "User",
                "gender": "M",
                "street": "Unknown street",
                "one_city": "Unknown city",
                "us_state": "CA",
                "post_code": 99999,
                "lat": 40.0,
                "lon": -75.0,
                "population_city": 100000,
                "jobs": "Unknown job",
                "merchant_lat": 40.5,
                "merchant_lon": -74.5,
            }
        ]
    )
    features = transform(row, metadata)
    assert features.columns.tolist() == metadata["feature_columns"]
    assert features.shape == (1, len(metadata["feature_columns"]))
    assert features.isna().sum().sum() == 0
