import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_and_preprocess():
    finance = pd.read_csv("data/finance.csv")
    operations = pd.read_csv("data/operations.csv")
    hr = pd.read_csv("data/hr.csv")
    risk = pd.read_csv("data/risk.csv")

    X = pd.concat([finance, operations, hr], axis=1)
    y = risk['RiskScore']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y