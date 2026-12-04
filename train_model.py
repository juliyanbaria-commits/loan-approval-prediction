"""Retrain both models from loan_dataset_10000.csv."""
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

df = pd.read_csv("loan_dataset_10000.csv")
X = df.drop(columns=["Loan_Status"])
y = df["Loan_Status"]
numeric = X.select_dtypes(exclude="object").columns.tolist()
categorical = X.select_dtypes(include="object").columns.tolist()
prep = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical)
])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
models = {
    "decision_tree": Pipeline([("prep", prep), ("model", DecisionTreeClassifier(max_depth=8, min_samples_leaf=12, random_state=42))]),
    "logistic_regression": Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=2000))])
}
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results[name] = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist()
    }
    joblib.dump(model, f"{name}.joblib")
with open("model_metrics.json", "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))
