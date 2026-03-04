from xgboost import XGBRegressor
from src.preprocess import load_and_preprocess
import joblib
import numpy as np
from sklearn.metrics import mean_squared_error

def train():
    X, y = load_and_preprocess()
    model = XGBRegressor(n_estimators=150, max_depth=5, learning_rate=0.1)
    model.fit(X, y)

    # Predict on training set to show RMSE
    y_pred = model.predict(X)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    print("Training RMSE:", round(rmse, 3))

    # Save model
    joblib.dump(model, "models/risk_model.pkl")
    print("Model saved successfully.")

if __name__ == "__main__":
    train()