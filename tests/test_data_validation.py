import pandas as pd
from src.data_validation import REQUIRED_COLUMNS


def test_required_columns_defined():
    assert "TransactionID" in REQUIRED_COLUMNS
    assert "isFraud" in REQUIRED_COLUMNS
    assert "TransactionAmt" in REQUIRED_COLUMNS


def test_sample_dataframe_has_target():
    sample = pd.DataFrame({
        "TransactionID": [1, 2],
        "isFraud": [0, 1],
        "TransactionAmt": [100.0, 250.0],
        "ProductCD": ["W", "C"],
        "card1": [1234, 5678]
    })

    assert "isFraud" in sample.columns
    assert sample["isFraud"].isin([0, 1]).all()