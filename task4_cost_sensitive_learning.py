import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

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

# Save transaction amount for business impact analysis
transaction_amount = data["TransactionAmt"]

if "TransactionID" in X.columns:
    X = X.drop(columns=["TransactionID"])


# =========================
# 3. Identify numeric and categorical columns
# =========================

numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()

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
# 5. Encoding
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

# Frequency encoding for high-cardinality columns
for col in high_cardinality_cols:
    freq_map = X[col].value_counts(normalize=True)
    X[col] = X[col].map(freq_map)

# One-hot encoding for low-cardinality columns
X = pd.get_dummies(X, columns=low_cardinality_cols, drop_first=True)

print("Encoding completed.")
print("Final feature shape:", X.shape)


# =========================
# 6. Train-test split
# =========================

X_train, X_test, y_train, y_test, amount_train, amount_test = train_test_split(
    X,
    y,
    transaction_amount,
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

def evaluate_model(model, X_test_data, y_test_data, amount_test_data, model_name):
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

    # Business impact assumptions
    # False negative = fraud missed, platform loses transaction amount.
    # False positive = legitimate transaction flagged, manual review/customer friction cost.
    false_alarm_cost = 10

    y_test_series = pd.Series(y_test_data).reset_index(drop=True)
    y_pred_series = pd.Series(y_pred)

    amount_series = pd.Series(amount_test_data).reset_index(drop=True)

    missed_fraud_loss = amount_series[(y_test_series == 1) & (y_pred_series == 0)].sum()
    false_alarm_loss = fp * false_alarm_cost
    total_business_cost = missed_fraud_loss + false_alarm_loss

    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("AUC-ROC:", round(auc, 4))

    print("\nConfusion Matrix:")
    print(cm)

    print("\nFraud Class Details:")
    print("True Fraud Detected, TP:", tp)
    print("Fraud Missed, FN:", fn)
    print("False Fraud Alarms, FP:", fp)
    print("Correct Non-Fraud, TN:", tn)

    print("\nBusiness Impact:")
    print("Estimated fraud loss from missed fraud:", round(missed_fraud_loss, 2))
    print("Estimated false alarm cost:", round(false_alarm_loss, 2))
    print("Estimated total business cost:", round(total_business_cost, 2))

    return {
        "Model": model_name,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "AUC-ROC": auc,
        "TP Fraud Detected": tp,
        "FN Fraud Missed": fn,
        "FP False Alarms": fp,
        "TN Correct Non-Fraud": tn,
        "Estimated Fraud Loss": missed_fraud_loss,
        "Estimated False Alarm Cost": false_alarm_loss,
        "Estimated Total Business Cost": total_business_cost
    }


results = []


# =========================
# 9. Standard training
# =========================

print("\nTraining Model 1: Standard LightGBM")

standard_model = LGBMClassifier(
    n_estimators=100,
    learning_rate=0.1,
    random_state=42,
    n_jobs=-1
)

standard_model.fit(X_train_scaled, y_train)

results.append(
    evaluate_model(
        standard_model,
        X_test_scaled,
        y_test,
        amount_test,
        "Standard Training"
    )
)


# =========================
# 10. Cost-sensitive training
# =========================
# Higher penalty for false negatives:
# Fraud class receives higher weight using scale_pos_weight.
# This forces the model to care more about fraud cases.

print("\nTraining Model 2: Cost-Sensitive LightGBM")

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = negative_count / positive_count

print("Negative samples:", negative_count)
print("Positive fraud samples:", positive_count)
print("scale_pos_weight:", round(scale_pos_weight, 2))

cost_sensitive_model = LGBMClassifier(
    n_estimators=100,
    learning_rate=0.1,
    random_state=42,
    n_jobs=-1,
    scale_pos_weight=scale_pos_weight
)

cost_sensitive_model.fit(X_train_scaled, y_train)

results.append(
    evaluate_model(
        cost_sensitive_model,
        X_test_scaled,
        y_test,
        amount_test,
        "Cost-Sensitive Training"
    )
)


# =========================
# 11. Save comparison
# =========================

results_df = pd.DataFrame(results)

print("\nFinal Cost-Sensitive Learning Comparison:")
print(results_df)

results_df.to_csv("task4_cost_sensitive_results.csv", index=False)

print("\nTask 4 completed successfully.")
print("Output file saved: task4_cost_sensitive_results.csv")