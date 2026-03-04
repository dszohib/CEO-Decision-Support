import pandas as pd
import numpy as np
import os

def generate_dataset(n_samples=500):
    os.makedirs("data", exist_ok=True)

    # Finance data
    revenue = np.random.normal(100,20,n_samples)
    profit = revenue * np.random.uniform(0.05,0.25,n_samples)
    cost = revenue - profit

    # Operations
    efficiency = np.random.uniform(70,100,n_samples)
    production = np.random.randint(1000,5000,n_samples)

    # HR
    employee_satisfaction = np.random.uniform(50,100,n_samples)
    attrition_rate = np.random.uniform(1,15,n_samples)

    # Risk Score (target)
    risk_score = 0.3*(100-efficiency) + 0.3*attrition_rate + 0.4*(100-employee_satisfaction)

    finance_df = pd.DataFrame({'Revenue':revenue, 'Profit':profit, 'Cost':cost})
    operations_df = pd.DataFrame({'Efficiency':efficiency, 'Production':production})
    hr_df = pd.DataFrame({'EmployeeSatisfaction':employee_satisfaction, 'AttritionRate':attrition_rate})
    risk_df = pd.DataFrame({'RiskScore':risk_score})

    finance_df.to_csv("data/finance.csv", index=False)
    operations_df.to_csv("data/operations.csv", index=False)
    hr_df.to_csv("data/hr.csv", index=False)
    risk_df.to_csv("data/risk.csv", index=False)

    print("CEO-level synthetic dataset generated.")

if __name__=="__main__":
    generate_dataset()