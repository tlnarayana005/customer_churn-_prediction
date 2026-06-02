# Customer Churn Prediction Documentation

## Objective
Predict which customers are likely to churn, explain churn drivers, and deploy a retention-ready analytics solution.

## Business Use Case
A telecom or subscription provider wants to reduce churn by identifying customers at risk, understanding why they leave, and executing targeted retention campaigns.

## Key deliverables
- Model outputs: churn probability, risk score, and recommended segments
- Business KPIs: churn rate, revenue lost, CLV, retention lift
- Dashboard: customer counts, churn metrics, revenue loss, trend analysis, segment filters
- Deployment: interactive app for stakeholders and API for integration

## Modeling and analytics flow
1. Load data from CSV
2. Inspect and clean missing values
3. Convert categorical variables to numeric encodings
4. Scale numerical features and remove outliers
5. Train and compare models: Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM
6. Evaluate using accuracy, precision, recall, F1, ROC-AUC, confusion matrix
7. Extract feature importance and interpret top churn drivers
8. Build customer risk score and CLV estimation
9. Deploy apps and document dashboard measures

## Advanced enhancements
- Customer Lifetime Value prediction
- Churn risk score generation
- K-Means customer segmentation
- Retention recommendations based on feature profiles
- SQL query library for operational analytics
