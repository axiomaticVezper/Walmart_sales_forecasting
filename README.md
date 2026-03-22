# Walmart Store Sales Forecasting: An XGBoost Machine Learning Approach

## ✅ Project Objective & Business Problem
Retail giants face a massive challenge in inventory allocation. Overstocking leads to high holding costs and markdowns, while understocking during peak holiday seasons leads to lost revenue and customer dissatisfaction. The objective of this project was to build a machine learning model that forecasts weekly department-wide sales for Walmart stores, prioritizing accuracy during high-stakes holiday weeks. Accurate forecasting allows for optimized supply chain management and maximized revenue during critical surges.

## ✅ Dataset Description
* **Data Sources:** Merged historical weekly sales data, store details (size and type), and external factors including regional temperature, fuel prices, Consumer Price Index (CPI), and unemployment rates.
* **Data Preparation & Cleaning:** Removed negative sales anomalies (such as returns) to prevent skewed training. Handled missing promotional markdown data safely, ensuring historical accuracy without introducing bias.

## ✅ Exploratory Data Analysis (EDA)
* **Sales Spikes:** Massive non-linear sales surges were observed during Thanksgiving and Christmas weeks.
* **Store Type Influence:** Store "Type A" consistently drove the highest volume of sales across most departments. 
* **External Factors:** Features like temperature and fuel price showed varying but minor direct linear correlations, suggesting complex non-linear relationships with overall sales.

## ✅ Feature Engineering & Model Selection
To capture time-series momentum and seasonality, several features were engineered:
* **Chronological Extraction:** Extracted Month, Week, and Year from the date to help the model learn annual seasonality.
* **Historical Lags:** Engineered `Sales_Lag_1` and `Sales_Lag_4` to give models immediate and monthly historical context.
* **Rolling Averages:** Implemented a 4-week rolling mean (`Sales_Rolling_Mean_4`) to smooth out weekly noise and capture broader momentum.

**Model Selection:**
* **Linear Regression:** Tested as a simplistic baseline.
* **Random Forest Regressor:** Tested for its ability to handle non-linear relationships and robustness to outliers.
* **XGBoost Regressor:** Tested as a gradient boosting method that iteratively corrects errors, often yielding the highest accuracy for tabular time-series data. 
* **Validation:** Strict chronological splitting (80% Train / 20% Test) rather than random shuffling was used to prevent time-series data leakage.

## ✅ Model Performance Evaluation
Models were primarily evaluated on **WMAE (Weighted Mean Absolute Error)**, a custom metric reflecting the business priority of penalizing holiday forecasting errors 5x heavier than normal weeks.

* **Baseline (Linear Regression):** Failed. Could not capture the non-linear holiday spikes and resulted in a high WMAE of ~$1,380. 
* **Random Forest Regressor:** Strong performance achieving a WMAE of $1,168. Handled outliers well but was computationally heavy.
* **XGBoost Regressor (Champion):** Exceptional performance achieving the lowest WMAE of **$1,158.86** and an **$R^2$ of 0.9883**. It delivered the highest accuracy and the fastest training time.

## ✅ Business Insights & Recommendations
* **Precision Allocation:** Pre-allocate high-demand inventory 3-4 weeks prior to Thanksgiving and Christmas, specifically targeting top-performing departments in Type A stores.
* **Safety Buffers:** Maintain a 5-10% safety stock buffer for top-tier departments during Q4, as the model showed slight residual variance at the absolute highest volume peaks.
* **Labor Optimization:** Utilize the 4-week rolling predictions to adjust hourly labor staffing. This ensures maximum floor coverage during traffic surges while reducing payroll waste in slower months like January.

## ✅ Challenges & Future Improvements
* **Metric Limitations:** MAPE proved invalid for this dataset due to departments occasionally recording near-zero sales, inflating percentage errors to infinity. 
* **Extrapolation Limits:** As a tree-based model, XGBoost struggles to extrapolate beyond the maximum values present in the training set (e.g., hyper-inflation scenarios).
* **Future Integrations:** The remaining error variance is likely tied to uncaptured external factors. Future improvements should explore integrating local competitor pricing, online store cannibalization data, and localized marketing campaign metrics. Building an LSTM model could also be explored if daily forecasting is required.