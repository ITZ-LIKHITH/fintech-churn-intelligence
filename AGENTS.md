# Project rules

Build a FinTech Customer Churn Prediction and Retention Intelligence System using Python 3.12, Streamlit, MySQL, SQLAlchemy, PyMySQL, Pandas, NumPy, Plotly, Scikit-learn, Joblib, Pytest and python-dotenv.

1. Inspect existing project files before writing code.
2. Do not retrain or replace the trained model.
3. Do not modify original datasets, saved models, preprocessing artifacts, evaluation outputs or profiling reports.
4. Use models/model_config.json as the source of truth for feature names, feature order and thresholds.
5. The trained model contains preprocessing. Pass raw selected features to it; never apply preprocessing twice.
6. Never include customer_id, churn_90d or risk_segment as model input features.
7. Write modular, beginner-readable Python code.
8. Use pathlib for file paths.
9. Store database credentials in .env; never commit that file.
10. Never hardcode passwords or fabricate model metrics.
11. Classify using predict_proba and the configured optimized threshold, not model.predict().
12. Distinguish historical test predictions from new application predictions; never overwrite historical outputs.
13. Present the system as a decision-support prototype, not a production-ready financial system.
14. Develop one module at a time and test it before proceeding.
15. Explain created files and provide commands to run them.

## Reference facts

Dataset: 100,000 customers, 17 columns, target churn_90d, actual churn rate 5%.
Final model: calibrated Logistic Regression with 14 configured features.
Classification/high-risk threshold: 0.13; medium-risk threshold: 0.065.
Historical test metrics: accuracy 92.44%, precision 24.04%, recall 23.70%, F1 0.2387, ROC-AUC 0.7389, average precision 0.1781. Read configuration and evaluation outputs for exact values.

## Initialization scope

Only initialize the project. Do not implement the database, prediction service or dashboard until requested.
Use .venv/Scripts/python.exe on Windows; the default system interpreter is not the project interpreter.
