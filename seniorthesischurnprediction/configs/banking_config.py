config = {
    "target": "Exited",
    "drop_cols": ["RowNumber", "CustomerId", "Surname"],
    "categorical_cols": ["Geography", "Gender"],
    "numerical_cols": [
        "CreditScore", "Age", "Tenure", "Balance",
        "NumOfProducts", "HasCrCard", "IsActiveMember",
        "EstimatedSalary"
    ],
    "target_positive": 1
}