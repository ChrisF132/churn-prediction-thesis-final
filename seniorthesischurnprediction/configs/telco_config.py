config = {
    "target": "Churn",
    "drop_cols": ["customerID"],
    "categorical_cols": [
        "gender", "Partner", "Dependents", "PhoneService",
        "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract",
        "PaperlessBilling", "PaymentMethod"
    ],
    "numerical_cols": ["tenure", "MonthlyCharges", "TotalCharges"],
    "target_positive": "Yes"
}