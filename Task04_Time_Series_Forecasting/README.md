# Task 04 — Time-Series Forecasting and Model Interpretability

## Overview

This project focuses on analyzing retail sales data, developing time-series forecasting models, and interpreting model predictions.

The workflow includes data preparation, exploratory analysis, seasonality analysis, stationarity testing, forecasting, model evaluation, residual diagnostics, and SHAP-based model interpretability.

## Objectives

- Analyze historical retail sales data.
- Identify trends and seasonal patterns.
- Examine time-series stationarity.
- Develop and evaluate forecasting models.
- Build a SARIMA forecasting model.
- Analyze residuals and model performance.
- Interpret model predictions using SHAP.
- Present findings through visualizations, an HTML dashboard, and a PDF report.

## Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Statsmodels
- Scikit-learn
- SHAP
- HTML

## Techniques

- Exploratory Data Analysis
- Monthly Seasonality Analysis
- Stationarity Testing (ADF)
- ACF and PACF Analysis
- Time-Series Decomposition
- Baseline Forecasting
- Exponential Smoothing
- Holt and Holt-Winters Methods
- SARIMA Forecasting
- Residual Diagnostics
- SHAP Model Interpretability

## Selected Model

**SARIMA(1,0,1) × (1,0,1,7)**

## Test Performance

| Metric | Result |
|---|---:|
| MAE | 374.83 |
| RMSE | 591.27 |
| MAPE | 17.09% |

## Project Structure

- `src/` — Python scripts for data processing, analysis, forecasting, and interpretability.
- `data/` — Prepared retail sales data and supporting datasets.
- `results/` — Forecasts, evaluation metrics, diagnostic outputs, CSV files, and visualizations.
- `dashboard/` — HTML dashboard.
- `report/` — Final project whitepaper in PDF format.

## Important Note About Data

The original `train.csv` dataset (approximately 116.2 MB) is not included in this repository because it exceeds GitHub's 100 MB file limit.

You can download the original dataset from the official Kaggle competition page:

**Dataset:** [Store Sales - Time Series Forecasting (Kaggle)](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data)

Download `train.csv` from the Data section.

The prepared dataset, `data/retail_sales.csv`, is already included in this repository and can be used directly by the analysis scripts.

The `extract_data.py` script requires the original `train.csv` file to regenerate the prepared dataset.

## Author

**Shah Saad**

PROGREE Data Science Internship
