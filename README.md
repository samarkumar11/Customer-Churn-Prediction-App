# 📊 Customer Churn Prediction & Segmentation

An **end-to-end Machine Learning project** focused on predicting customer churn, segmenting customers based on behavior, and identifying **high-value customers at risk**.  
The solution combines **supervised and unsupervised learning**, advanced feature engineering, and is deployed as an **interactive Streamlit application using Docker**.

---

## 🚀 Project Overview

Customer churn is a major challenge in subscription-based businesses such as telecom.  
This project provides a **data-driven solution** to:

- Understand key drivers behind customer churn  
- Predict which customers are likely to churn  
- Segment customers into meaningful behavioral groups  
- Identify **high-value, high-risk customers** for proactive retention  
- Deliver predictions through a deployable, user-friendly web application  

---

## 🧠 Machine Learning Approach

### 1️⃣ Data Preprocessing & Feature Engineering
- Cleaned and converted `TotalCharges` to numeric values  
- Handled missing values and inconsistent records  
- Engineered business-focused features:
  - `num_services` – total subscribed services  
  - `is_monthly_contract` – churn-prone contract indicator  
  - `high_value_customer` – based on monthly charges  
  - `CLV` (Customer Lifetime Value) = `MonthlyCharges × tenure`  
- One-hot encoding for categorical features  
- Feature scaling using **StandardScaler**

---

### 2️⃣ Customer Segmentation (Unsupervised Learning)
- Applied **K-Means clustering** to group customers by behavior  
- Optimal number of clusters selected using the **Elbow Method** (4 clusters)  
- Segment profiling revealed distinct churn patterns and customer value levels  

---

### 3️⃣ Churn Prediction (Supervised Learning)
- Evaluated **Logistic Regression** and **XGBoost Classifier**  
- Final model: **XGBoost**, selected for superior performance  
- Tuned hyperparameters:
  - `n_estimators = 300`
  - `max_depth = 5`
  - `learning_rate = 0.05`
- Model interpretability using:
  - XGBoost Feature Importance  
  - SHAP values for explainability  

---

### 4️⃣ Churn Risk Grouping
Customers are classified into:
- **Low Risk**
- **High Value – At Risk**
- **Low Value – At Risk**

This enables **prioritized and cost-effective retention strategies**.

---

## ✨ Key Results & Business Impact

- 🎯 **Model Accuracy:** **85% overall accuracy**
- 📈 **Churn Class Performance:** F1-score of **0.56** for churned customers  
- 🔍 **Top Churn Drivers Identified:**
  - Month-to-month contracts (`is_monthly_contract`)
  - Fiber optic internet service
  - Customer segment membership  
- 🚨 **Critical Segment Identified:** One segment showed a churn rate of **51.39%**
- 💡 **Actionable Insights:** Businesses can focus retention efforts on **High Value – At Risk** customers, improving ROI
- 🖥️ **Production-Ready App:** Interactive Streamlit dashboard for real-time predictions

---

## 🛠️ Tech Stack

- **Python**
- **Pandas, NumPy**
- **Scikit-learn**
- **XGBoost**
- **SHAP**
- **Streamlit**
- **Docker**

---

## ▶️ How to Use

1. **Run the Jupyter Notebook**
   - Preprocess data
   - Train models
   - Save artifacts:
     - `churn_model.pkl`
     - `scaler.pkl`
     - `feature_columns.pkl`

2. **Launch the Streamlit App**
   ```bash
   streamlit run app.py

