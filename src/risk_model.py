from xgboost import XGBRegressor
from src.preprocess import load_and_preprocess
import joblib

def train_risk_model():
    X, y = load_and_preprocess()
    model = XGBRegressor(n_estimators=150, max_depth=5, learning_rate=0.1)
    model.fit(X, y)
    joblib.dump(model,"models/risk_model.pkl")
    print("Risk model trained and saved.")

if __name__=="__main__":
    train_risk_model()