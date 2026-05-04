import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight

from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler


# =========================
# 1. Load data
# =========================

print("Loading IEEE CIS Fraud Detection dataset...")

transaction = pd.read_csv("train_transaction.csv")
identity = pd.read_csv("train_identity.csv")

data = transaction.merge(identity, on="TransactionID", how="left")

print("Dataset shape after merge:", data.shape)


# =========================
# 2. Basic target setup
# =========================

target_col = "isFraud"

y = data[target_col]
X = data.drop(columns=[target_col])

# Remove TransactionID because it is an identifier, not useful for model learning
if "TransactionID" in X.columns:
    X = X.drop(columns=["TransactionID"])


# =========================
# 3. Identify numeric and categorical columns
# =========================

numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()

print("Numeric columns:", len(numeric_cols))
print("Categorical columns:", len(categorical_cols))


# =========================
# 4. Missing value handling
# =========================
# Numeric missing values:
# Use median because it is robust to outliers.
#
# Categorical missing values:
# Use "missing" as a separate category because missingness itself may be useful in fraud detection.

numeric_imputer = SimpleImputer(strategy="median")
categorical_imputer = SimpleImputer(strategy="constant", fill_value="missing")

X[numeric_cols] = numeric_imputer.fit_transform(X[numeric_cols])
X[categorical_cols] = categorical_imputer.fit_transform(X[categorical_cols])

print("Missing values handled.")


# =========================
# 5. High-cardinality categorical feature handling
# =========================
# High-cardinality means categorical columns with many unique values.
# To keep it simple and fast:
# - Low-cardinality columns: one-hot encoding
# - High-cardinality columns: frequency encoding

high_cardinality_cols = []
low_cardinality_cols = []

for col in categorical_cols:
    unique_count = X[col].nunique()
    if unique_count > 20:
        high_cardinality_cols.append(col)
    else:
        low_cardinality_cols.append(col)

print("High-cardinality categorical columns:", len(high_cardinality_cols))
print("Low-cardinality categorical columns:", len(low_cardinality_cols))


# Frequency encoding for high-cardinality columns
for col in high_cardinality_cols:
    freq_map = X[col].value_counts(normalize=True)
    X[col] = X[col].map(freq_map)


# One-hot encoding for low-cardinality columns
X = pd.get_dummies(X, columns=low_cardinality_cols, drop_first=True)

print("Categorical encoding completed.")
print("Shape after encoding:", X.shape)


# =========================
# 6. Train-test split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

print("Fraud percentage in training data:")
print(y_train.value_counts(normalize=True))


# =========================
# 7. Scale features
# =========================
# Scaling helps SMOTE because SMOTE uses distance-based interpolation.

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# =========================
# 8. Evaluation function
# =========================

def evaluate_model(model, X_test_data, y_test_data, strategy_name):
    y_pred = model.predict(X_test_data)
    y_prob = model.predict_proba(X_test_data)[:, 1]

    precision = precision_score(y_test_data, y_pred, zero_division=0)
    recall = recall_score(y_test_data, y_pred, zero_division=0)
    f1 = f1_score(y_test_data, y_pred, zero_division=0)
    auc = roc_auc_score(y_test_data, y_prob)

    print("\n==============================")
    print(strategy_name)
    print("==============================")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("AUC-ROC:", round(auc, 4))

    return {
        "Strategy": strategy_name,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "AUC-ROC": auc
    }


results = []


# =========================
# Strategy 1: Class weighting
# =========================
# This gives higher importance to fraud cases during model training.

print("\nTraining Strategy 1: Class Weighting")

model_class_weight = RandomForestClassifier(
    n_estimators=50,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model_class_weight.fit(X_train_scaled, y_train)

results.append(
    evaluate_model(
        model_class_weight,
        X_test_scaled,
        y_test,
        "Strategy 1: Class Weighting"
    )
)


# =========================
# Strategy 2: Random undersampling
# =========================
# This reduces the number of non-fraud cases to balance the dataset.

print("\nTraining Strategy 2: Random Undersampling")

undersampler = RandomUnderSampler(random_state=42)
X_train_under, y_train_under = undersampler.fit_resample(X_train_scaled, y_train)

print("After undersampling:")
print(pd.Series(y_train_under).value_counts())

model_under = RandomForestClassifier(
    n_estimators=50,
    random_state=42,
    n_jobs=-1
)

model_under.fit(X_train_under, y_train_under)

results.append(
    evaluate_model(
        model_under,
        X_test_scaled,
        y_test,
        "Strategy 2: Random Undersampling"
    )
)


# =========================
# Strategy 3: SMOTE
# =========================
# SMOTE creates synthetic fraud samples.
# To keep runtime low, we first undersample majority class slightly, then apply SMOTE.

print("\nTraining Strategy 3: SMOTE")

# Using sampling_strategy=0.1 means fraud samples become 10% of majority class.
smote = SMOTE(random_state=42, sampling_strategy=0.1)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

print("After SMOTE:")
print(pd.Series(y_train_smote).value_counts())

model_smote = RandomForestClassifier(
    n_estimators=50,
    random_state=42,
    n_jobs=-1
)

model_smote.fit(X_train_smote, y_train_smote)

results.append(
    evaluate_model(
        model_smote,
        X_test_scaled,
        y_test,
        "Strategy 3: SMOTE"
    )
)


# =========================
# 9. Save comparison table
# =========================

results_df = pd.DataFrame(results)
results_df.to_csv("task2_imbalance_comparison.csv", index=False)

print("\nFinal Imbalance Handling Comparison:")
print(results_df)

print("\nTask 2 completed successfully.")
print("Output file saved: task2_imbalance_comparison.csv")