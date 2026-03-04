import joblib
from src.preprocess import load_and_preprocess

def recommend_actions():
    X, _ = load_and_preprocess()
    model = joblib.load("models/risk_model.pkl")
    predicted_risk = model.predict(X)

    actions = []
    for risk in predicted_risk:
        if risk > 20:
            actions.append("Focus on operational efficiency and HR satisfaction")
        else:
            actions.append("Maintain current strategy")
    return actions

if __name__=="__main__":
    acts = recommend_actions()
    print("Sample recommendations:", acts[:5])