import pandas as pd


REQUIRED_COLUMNS = [
    "TransactionID",
    "isFraud",
    "TransactionAmt",
    "ProductCD",
    "card1"
]


def validate_data(file_path: str = "sample_train_transaction.csv") -> bool:
    data = pd.read_csv(file_path, nrows=1000)

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in data.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    missing_rate = data.isnull().mean().mean()

    if missing_rate > 0.80:
        raise ValueError("Dataset has too many missing values.")

    if "isFraud" not in data.columns:
        raise ValueError("Target column isFraud is missing.")

    print("Data validation passed.")
    print("Average missing rate:", round(missing_rate, 4))

    return True


if __name__ == "__main__":
    validate_data()