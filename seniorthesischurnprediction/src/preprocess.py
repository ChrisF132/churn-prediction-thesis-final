import pandas as pd
from sklearn.preprocessing import StandardScaler

def pipeline(df, config):
    # Drop identifier columns
    df = df.drop(columns=config["drop_cols"])

    # Fix TotalCharges type issue if present
    for col in config["numerical_cols"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill missing numerical values with column mean
    df[config["numerical_cols"]] = df[config["numerical_cols"]].fillna(
        df[config["numerical_cols"]].mean()
    )

    # Encode target column as 0/1
    df[config["target"]] = (
        df[config["target"]] == config["target_positive"]
    ).astype(int)

    # Encode categorical columns as dummy variables
    df = pd.get_dummies(df, columns=config["categorical_cols"])

    # Scale numerical columns
    scaler = StandardScaler()
    df[config["numerical_cols"]] = scaler.fit_transform(
        df[config["numerical_cols"]]
    )

    # Separate features and target
    X = df.drop(columns=[config["target"]])
    y = df[config["target"]]

    return X, y