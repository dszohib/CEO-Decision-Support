from xgboost import XGBRegressor
from src.preprocess import load_and_preprocess
import joblib
import numpy as np

def suggest_strategy():
    X, y = load_and_preprocess()
    model = XGBRegressor(n_estimators=150, max_depth=5, learning_rate=0.1)
    model.fit(X, y)

    # Simulate strategy recommendation: Reduce RiskScore by tweaking KPIs
    recommendations = []
    for xi in X:
        adj_efficiency = min(xi[3]+5,100)  # efficiency index
        adj_satisfaction = min(xi[4]+5,100) # satisfaction
        xi_adj = xi.copy()
        xi_adj[3] = adj_efficiency
        xi_adj[4] = adj_satisfaction
        predicted_risk = model.predict(xi_adj.reshape(1,-1))[0]
        recommendations.append(predicted_risk)

    return np.array(recommendations)

if __name__=="__main__":
    recs = suggest_strategy()
    print("Sample recommended risk scores:", recs[:5])