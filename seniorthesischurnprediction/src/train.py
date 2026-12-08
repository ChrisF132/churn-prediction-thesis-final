import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN

def get_models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=100, random_state=42, eval_metric="logloss", verbosity=0)
    }

def apply_imbalance_strategy(X, y, strategy):
    if strategy == "none":
        return X, y
    elif strategy == "smote":
        sm = SMOTE(random_state=42)
        return sm.fit_resample(X, y)
    elif strategy == "smoteenn":
        sm = SMOTEENN(random_state=42)
        return sm.fit_resample(X, y)

def evaluate_model(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "AUC": round(roc_auc_score(y_test, y_prob), 4),
        "F1": round(f1_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4)
    }

def run_experiments(X, y, dataset_name):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    strategies = ["none", "smote", "smoteenn"]
    models = get_models()
    results = []
    for strategy in strategies:
        X_train_bal, y_train_bal = apply_imbalance_strategy(X_train, y_train, strategy)
        for model_name, model in models.items():
            print(f"Running {model_name} with {strategy}...")
            metrics = evaluate_model(model, X_train_bal, X_test, y_train_bal, y_test)
            results.append({
                "Dataset": dataset_name,
                "Model": model_name,
                "Strategy": strategy,
                "AUC": metrics["AUC"],
                "F1": metrics["F1"],
                "Precision": metrics["Precision"],
                "Recall": metrics["Recall"]
            })
    return pd.DataFrame(results)