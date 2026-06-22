import pandas as pd

from fraud_detection.modeling import TransactionFeatureEngineer


def test_feature_engineering_adds_amount_and_cyclical_time_features():
    frame = pd.DataFrame({"Time": [0, 43_200], "Amount": [0.0, 99.0], "V1": [1.0, 2.0]})
    transformed = TransactionFeatureEngineer().fit_transform(frame)
    assert {"log_amount", "hour_sin", "hour_cos"} <= set(transformed.columns)
    assert transformed.loc[0, "log_amount"] == 0.0
    assert transformed.loc[0, "hour_cos"] == 1.0
