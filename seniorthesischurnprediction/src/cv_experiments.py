import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN


def prepare_data(df, config):
    # Same cleaning as before, but no scaling or filling here.
    # Those happen inside each cross-validation fold instead.
    df = df.drop(columns=config["drop_cols"]).copy()
    for col in config["numerical_cols"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    y = (df[config["target"]] == config["target_positive"]).astype(int)
    X = pd.get_dummies(
        df.drop(columns=[config["target"]]),
        columns=config["categorical_cols"]
    )
    return X.astype(float), y


def get_models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=100, random_state=42,
                                 eval_metric="logloss", verbosity=0)
    }


def get_samplers():
    return {
        "none": "passthrough",
        "smote": SMOTE(random_state=42),
        "smoteenn": SMOTEENN(random_state=42)
    }


def build_pipeline(config, sampler, model):
    prep = ColumnTransformer(
        [("num", SkPipeline([
            ("impute", SimpleImputer(strategy="mean")),
            ("scale", StandardScaler())
        ]), config["numerical_cols"])],
        remainder="passthrough"
    )
    return Pipeline([("prep", prep), ("sampler", sampler), ("model", model)])


def run_cv(df, config, dataset_name, n_splits=5):
    X, y = prepare_data(df, config)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scoring = {
        "AUC": "roc_auc",
        "F1": "f1",
        "Precision": make_scorer(precision_score, zero_division=0),
        "Recall": "recall"
    }
    rows = []
    for s_name, sampler in get_samplers().items():
        for m_name, model in get_models().items():
            print(f"{dataset_name}: {m_name} with {s_name}...")
            pipe = build_pipeline(config, sampler, model)
            scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
            row = {"Dataset": dataset_name, "Model": m_name, "Strategy": s_name}
            for metric in scoring:
                vals = scores[f"test_{metric}"]
                row[f"{metric} mean"] = round(vals.mean(), 4)
                row[f"{metric} std"] = round(vals.std(), 4)
            rows.append(row)
    return pd.DataFrame(rows)