import pandas as pd
import pytest

from fraud_detection.data import load_transactions, stratified_three_way_split


def make_frame(rows: int = 100) -> pd.DataFrame:
    values = {"Time": range(rows), "Amount": range(rows), "Class": [0] * 90 + [1] * 10}
    values.update({f"V{i}": range(rows) for i in range(1, 29)})
    return pd.DataFrame(values)


def test_three_way_split_is_disjoint_and_stratified():
    split = stratified_three_way_split(make_frame(), random_state=7)
    X_train, X_validation, X_test, y_train, y_validation, y_test = split
    assert (len(X_train), len(X_validation), len(X_test)) == (60, 20, 20)
    assert set(X_train.index).isdisjoint(X_validation.index)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert y_train.mean() == y_validation.mean() == y_test.mean() == 0.1


def test_loader_validates_and_deduplicates(tmp_path):
    frame = make_frame()
    path = tmp_path / "transactions.csv"
    pd.concat([frame, frame.iloc[[0]]]).to_csv(path, index=False)
    loaded = load_transactions(path)
    assert len(loaded) == 100


def test_loader_rejects_missing_schema(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"Class": [0, 1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_transactions(path)


def test_loader_reports_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_transactions(tmp_path / "missing.csv")
