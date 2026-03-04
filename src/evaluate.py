from sklearn.metrics import mean_squared_error
from src.preprocess import load_and_preprocess
from xgboost import XGBRegressor
import numpy as np

def evaluate():
    # Load and preprocess
    X, y = load_and_preprocess()

    # Train model
    model = XGBRegressor(n_estimators=150, max_depth=5, learning_rate=0.1)
    model.fit(X, y)

    # Predict
    y_pred = model.predict(X)

    # Compute RMSE manually (avoiding squared=False)
    mse = mean_squared_error(y, y_pred)   # returns MSE
    rmse = np.sqrt(mse)                   # square root gives RMSE

    print("RMSE:", round(rmse, 3))

if __name__ == "__main__":
    evaluate()