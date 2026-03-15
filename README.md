# Advanced Customer Churn Prediction System

## Overview

This project presents a **senior-level, industry-style machine learning pipeline** for predicting customer churn using the **Telco Customer Churn dataset**. The system is designed not only to classify whether a customer is likely to churn, but also to support **business decision-making** through:

- churn probability estimation,
- threshold optimization,
- profit-based targeting,
- model explainability,
- customer risk segmentation,
- and retention campaign simulation.

The project reflects a practical, end-to-end workflow commonly used in **real-world customer analytics, retention modeling, and applied machine learning systems**.

---

## Business Problem

Customer churn is one of the most important business challenges in subscription-based industries such as telecommunications, SaaS, insurance, and banking. Losing existing customers reduces recurring revenue, increases acquisition costs, and weakens long-term profitability.

The purpose of this project is to build a predictive system that helps a business:

1. identify customers at high risk of churn,
2. intervene before cancellation occurs,
3. optimize retention campaigns,
4. interpret the main drivers of churn,
5. allocate retention budgets more efficiently.

This project goes beyond standard classification by incorporating **profit-based decision thresholds**, which makes it more aligned with business operations than a purely academic model.

---

## Dataset

**Dataset:** Telco Customer Churn Dataset

The dataset contains customer-level records with variables such as:

- customer tenure,
- contract type,
- payment method,
- monthly charges,
- total charges,
- service subscriptions,
- churn outcome.

### Target Variable
- `Churn`  
  - `Yes` = customer churned
  - `No` = customer did not churn

---

## Project Objectives

This project was designed to achieve the following goals:

- build a reliable churn prediction model,
- engineer domain-relevant features,
- compare multiple gradient boosting models,
- create a stacking ensemble,
- optimize thresholds for both **F1-score** and **estimated business profit**,
- explain model behavior using **permutation importance** and **SHAP**,
- segment customers by risk,
- simulate the business impact of retention campaigns.

---

## Core Pipeline Components

The script implements a complete end-to-end ML workflow.

### 1. Data Upload and Loading
The workflow is built for **Google Colab** and uses an uploaded CSV file as input.

### 2. Data Cleaning
The pipeline:
- removes identifier columns such as `customerID`,
- converts `TotalCharges` to numeric,
- fills missing numeric values using the median,
- standardizes the churn target.

### 3. Exploratory Data Analysis
The project includes visual analysis of:
- churn distribution,
- churn by contract type,
- monthly charges vs churn,
- tenure vs churn.

These plots help validate business assumptions before model training.

### 4. Advanced Feature Engineering
A major strength of this project is the feature engineering layer. Instead of relying only on raw variables, the script derives multiple behavioral and business-relevant predictors, including:

#### Lifecycle Features
- `tenure_group`
- `early_customer`

#### Contract Features
- `month_to_month`
- `contract_risk`

#### Payment and Billing Risk
- `electronic_payment`
- `billing_risk`

#### Service Engagement Features
- `num_services`
- `engagement`

#### Spending and Value Features
- `spend_per_tenure`
- `avg_monthly_spend`
- `monthly_per_service`
- `contract_price_ratio`
- `clv_proxy`
- `service_loyalty`
- `price_pressure`
- `tenure_charge_ratio`
- `service_value`
- `loyalty_index`
- `contract_engagement`

#### Composite Risk Index
- `risk_index`

These engineered features capture the kinds of latent churn signals that raw variables alone often fail to represent.

### 5. Encoding
Categorical variables are one-hot encoded using `pd.get_dummies()`.

### 6. Model Definition
Three strong tabular machine learning models are used as base learners:

- **XGBoost**
- **LightGBM**
- **CatBoost**

These are widely accepted in industry for structured data problems.

### 7. Cross-Validation Benchmarking
Each base model is evaluated using stratified cross-validation with:
- ROC-AUC
- F1-score

This provides a more rigorous estimate of generalization than a single train-test split.

### 8. Stacking Ensemble
A `StackingClassifier` combines:
- XGBoost,
- LightGBM,
- CatBoost,

with a **Logistic Regression** meta-model.

This ensemble is designed to leverage the complementary strengths of the three boosting methods.

### 9. Threshold Optimization
Instead of using the default classification threshold of `0.50`, the model searches for:

- **F1-optimized threshold**
- **profit-optimized threshold**

This is important because churn prediction is a business decision problem, not just a classification problem.

### 10. Profit-Based Retention Optimization
The script simulates campaign economics using configurable assumptions:

- `retention_cost = 40`
- `retention_value = 300`

This enables the system to estimate:
- total customers targeted,
- true churners captured,
- false positives,
- campaign cost,
- estimated preserved value,
- net profit.

### 11. Explainability
Two complementary explanation methods are used:

#### Permutation Importance
Applied to the full stacking model to estimate global feature importance.

#### SHAP
Applied to the XGBoost model for:
- local interpretability,
- global interpretability,
- bar and summary plots.

### 12. Customer Segmentation
Customers are segmented into:
- Low Risk
- Medium Risk
- High Risk

based on churn probability, making the results directly actionable for CRM and retention teams.

### 13. Artifact Saving
The script saves:
- trained stacking model (`advanced_churn_stacking_model.pkl`)
- metrics and threshold information (`advanced_churn_metrics.json`)

This supports future deployment and reproducibility.

---

## Modeling Strategy

This project follows a modeling strategy consistent with industry best practice for tabular classification:

1. engineer business-relevant predictors,
2. compare multiple gradient boosting algorithms,
3. ensemble the strongest learners,
4. optimize threshold based on business objectives,
5. explain the model,
6. simulate operational impact.

This is superior to building only a single raw classifier because it incorporates both **predictive performance** and **business usability**.

---

## Why This Project Is Industry-Grade

Many churn notebooks stop at:
- one model,
- default threshold,
- accuracy/F1 reporting,
- and maybe feature importance.

This project goes further by including:

- **stacked ensemble learning**
- **cross-validated model benchmarking**
- **threshold optimization**
- **profit optimization**
- **retention campaign simulation**
- **SHAP explainability**
- **risk segmentation**
- **artifact persistence**

This makes the project much closer to a deployable analytics system than a classroom exercise.

---

## Expected Outputs

The script produces:

- churn probability scores,
- F1-optimized predictions,
- profit-optimized predictions,
- confusion matrices,
- ROC curve,
- threshold optimization plots,
- permutation importance plot,
- SHAP summary plots,
- customer risk segment distribution,
- retention campaign simulation report.

---

## Example Business Questions This Project Answers

This system can help answer questions such as:

- Which customers are most likely to churn?
- What threshold should be used for churn targeting?
- Which features are driving churn the most?
- How many customers should we target in a retention campaign?
- What is the expected business value of targeting high-risk customers?
- Which customers belong to low, medium, or high churn-risk groups?

---

## Repository Structure

A recommended project structure is:

```text
advanced-churn-project/
│
├── data/
│   └── telco_customer_churn.csv
│
├── notebooks/
│   └── advanced_churn_project.ipynb
│
├── models/
│   └── advanced_churn_stacking_model.pkl
│
├── outputs/
│   └── advanced_churn_metrics.json
│
├── README.md
└── requirements.txt
