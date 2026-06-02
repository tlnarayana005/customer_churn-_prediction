# Customer Churn Prediction Project

## Overview
This project is built as a complete end-to-end customer churn prediction system for placement-ready data science and analytics interviews. It uses a telco-style customer churn dataset to teach business context, data preparation, exploratory analysis, feature engineering, model building, evaluation, deployment, and decision support.

## Business Problem
- **Customer churn** is when a customer stops using a product or service.
- **Why churn prediction matters:** retaining customers costs less than acquiring new ones; churn forecasting empowers proactive retention programs, reduces revenue loss, and improves customer lifetime value.
- **Business impact & KPIs:**
  - Churn rate
  - Revenue lost due to churn
  - Customer lifetime value (CLV)
  - Retention campaign ROI
  - Customer segmentation performance

## Dataset
- Recommended dataset: `Telco Customer Churn` from IBM Sample Data Sets.
- Public link: https://www.kaggle.com/blastchar/telco-customer-churn
- Use this data for telecom / subscription churn modeling.

### Column summary
- `customerID`: Unique customer identifier.
- `gender`: Customer gender.
- `SeniorCitizen`: Binary flag for customers age 65+.
- `Partner`: Whether the customer has a partner.
- `Dependents`: Whether the customer has dependents.
- `tenure`: Number of months the customer has stayed.
- `PhoneService`: Whether the customer subscribes to phone service.
- `MultipleLines`: Whether the customer has multiple lines.
- `InternetService`: Customer internet service provider type.
- `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`: Subscription services.
- `Contract`: Contract term (month-to-month, one year, two year).
- `PaperlessBilling`: Paperless billing preference.
- `PaymentMethod`: Customer payment method.
- `MonthlyCharges`: Monthly amount charged.
- `TotalCharges`: Total amount charged to date.
- `Churn`: Target variable (`Yes`/`No`).

## Project Architecture
1. Data collection
2. Data cleaning
3. Exploratory data analysis (EDA)
4. Feature engineering
5. Model building
6. Evaluation and comparison
7. Dashboard creation
8. Deployment to Streamlit / Flask / Render
9. Business recommendations

## Folder structure
- `data/` - dataset, sample outputs, and data notes
- `src/` - Python modules for loading, preprocessing, EDA, modeling, deployment
- `sql/` - interview-level SQL queries
- `docs/` - Power BI DAX, project documentation, interview prep

## Deployment options
- Streamlit app: `src/deploy_streamlit.py`
- Flask API: `src/deploy_flask.py`
- Render deployment config: `render.yaml`

## How to run
1. Install dependencies: `pip install -r requirements.txt`
2. Download the dataset to `data/telco_customer_churn.csv`
3. Run the pipeline: `python src/pipeline.py`
4. Launch dashboard:
   - Streamlit: `streamlit run src/deploy_streamlit.py`
   - Flask: `python src/deploy_flask.py`

## Interview preparation
See `interview_questions.md` for curated questions and case studies.

## Quick start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Download the Telco Customer Churn CSV and place it at `data/telco_customer_churn.csv`.

3. Train a model (this will save a model bundle to `models/churn_model.joblib`):

```bash
python src/pipeline.py --data data/telco_customer_churn.csv --out models/churn_model.joblib
```

4. Run the Streamlit app and upload a CSV of customers to get predictions:

```bash
streamlit run src/deploy_streamlit.py
```

Notes:
- The pipeline trains a simple logistic regression and saves a bundle containing the model, encoder, and scaler.
- Adjust hyperparameters by editing `src/pipeline.py`.
