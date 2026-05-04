import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


# =========================
# 1. Load dataset
# =========================

print("Loading IEEE CIS Fraud Detection dataset...")

if not os.path.exists("train_transaction.csv") or not os.path.exists("train_identity.csv"):
    raise FileNotFoundError(
        "Please place train_transaction.csv and train_identity.csv inside C:\\Users\\bilal\\fraud-task2"
    )

# Memory-safe loading
transaction = pd.read_csv("train_transaction.csv", nrows=50000)
identity = pd.read_csv("train_identity.csv")

data = transaction.merge(identity, on="TransactionID", how="left")

print("Dataset shape:", data.shape)


# =========================
# 2. Prepare target and features
# =========================

target_col = "isFraud"

y = data[target_col]
X = data.drop(columns=[target_col])

if "TransactionID" in X.columns:
    X = X.drop(columns=["TransactionID"])


# =========================
# 3. Identify columns
# =========================

numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()

print("Numeric columns:", len(numeric_cols))
print("Categorical columns:", len(categorical_cols))


# =========================
# 4. Missing value handling
# =========================

numeric_imputer = SimpleImputer(strategy="median")
categorical_imputer = SimpleImputer(strategy="constant", fill_value="missing")

X[numeric_cols] = numeric_imputer.fit_transform(X[numeric_cols])
X[categorical_cols] = categorical_imputer.fit_transform(X[categorical_cols])

print("Missing values handled.")


# =========================
# 5. High-cardinality handling and encoding
# =========================

high_cardinality_cols = []
low_cardinality_cols = []

for col in categorical_cols:
    if X[col].nunique() > 20:
        high_cardinality_cols.append(col)
    else:
        low_cardinality_cols.append(col)

print("High-cardinality categorical columns:", len(high_cardinality_cols))
print("Low-cardinality categorical columns:", len(low_cardinality_cols))

# Frequency encoding for high-cardinality features
for col in high_cardinality_cols:
    freq_map = X[col].value_counts(normalize=True)
    X[col] = X[col].map(freq_map)

# One-hot encoding for low-cardinality features
X = pd.get_dummies(X, columns=low_cardinality_cols, drop_first=True)

print("Encoding completed.")
print("Final feature shape:", X.shape)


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

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])


# =========================
# 7. Scaling
# =========================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# =========================
# 8. Evaluation function
# =========================

def evaluate_model(model, X_test_data, y_test_data, model_name):
    print("\n==============================")
    print(model_name)
    print("==============================")

    y_pred = model.predict(X_test_data)
    y_prob = model.predict_proba(X_test_data)[:, 1]

    precision = precision_score(y_test_data, y_pred, zero_division=0)
    recall = recall_score(y_test_data, y_pred, zero_division=0)
    f1 = f1_score(y_test_data, y_pred, zero_division=0)
    auc = roc_auc_score(y_test_data, y_prob)

    cm = confusion_matrix(y_test_data, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("AUC-ROC:", round(auc, 4))

    print("\nConfusion Matrix:")
    print(cm)

    print("\nFraud Class Confusion Matrix Details:")
    print("True Fraud Detected, TP:", tp)
    print("Fraud Missed, FN:", fn)
    print("False Fraud Alarms, FP:", fp)
    print("Correct Non-Fraud, TN:", tn)

    return {
        "Model": model_name,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "AUC-ROC": auc,
        "True Fraud Detected TP": tp,
        "Fraud Missed FN": fn,
        "False Fraud Alarms FP": fp,
        "Correct Non-Fraud TN": tn
    }


results = []


# =========================
# 9. Model 1: XGBoost
# =========================

print("\nTraining Model 1: XGBoost")

xgb_model = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

xgb_model.fit(X_train_scaled, y_train)

results.append(
    evaluate_model(
        xgb_model,
        X_test_scaled,
        y_test,
        "Model 1: XGBoost"
    )
)


# =========================
# 10. Model 2: LightGBM
# =========================

print("\nTraining Model 2: LightGBM")

lgbm_model = LGBMClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=-1,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

lgbm_model.fit(X_train_scaled, y_train)

results.append(
    evaluate_model(
        lgbm_model,
        X_test_scaled,
        y_test,
        "Model 2: LightGBM"
    )
)


# =========================
# 11. Model 3: Hybrid Model
# RF + Feature Selection
# =========================

print("\nTraining Model 3: Hybrid RF + Feature Selection")

# Select top 50 features to reduce complexity
k_features = min(50, X_train_scaled.shape[1])

selector = SelectKBest(
    score_func=mutual_info_classif,
    k=k_features
)

X_train_selected = selector.fit_transform(X_train_scaled, y_train)
X_test_selected = selector.transform(X_test_scaled)

print("Original feature count:", X_train_scaled.shape[1])
print("Selected feature count:", X_train_selected.shape[1])

hybrid_rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

hybrid_rf_model.fit(X_train_selected, y_train)

results.append(
    evaluate_model(
        hybrid_rf_model,
        X_test_selected,
        y_test,
        "Model 3: Hybrid RF + Feature Selection"
    )
)


# =========================
# 12. Save results
# =========================

results_df = pd.DataFrame(results)

print("\nFinal Model Complexity Comparison:")
print(results_df)

results_df.to_csv("task3_model_complexity_results.csv", index=False)

print("\nTask 3 completed successfully.")
print("Output file saved: task3_model_complexity_results.csv")