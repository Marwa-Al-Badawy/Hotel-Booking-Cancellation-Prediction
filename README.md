````markdown
# 🏨 Hotel Booking Cancellation Prediction

## 📌 Project Overview

### Project Title
**Hotel Booking Cancellation Prediction**

### Description
This project aims to predict whether a hotel reservation will be canceled or not using Machine Learning techniques. Predicting cancellations helps hotels reduce revenue loss, optimize room occupancy, and improve business decisions.

---

# 💼 Business Problem

Hotels suffer from frequent booking cancellations, which lead to:

- Revenue loss
- Empty rooms
- Poor resource planning
- Pricing issues

The goal is to build a Machine Learning model that predicts cancellations before the customer's arrival.

---

# 🎯 Objectives

- Analyze hotel booking data.
- Clean and preprocess the dataset.
- Perform Exploratory Data Analysis (EDA).
- Build multiple Machine Learning models.
- Compare model performance.
- Deploy the best model using Streamlit.

---

# 📊 Dataset

| Item | Details |
|------|---------|
| **Dataset Name** | Hotel Booking Demand Dataset |
| **Source** | Kaggle |
| **Rows** | 119,390 |
| **Columns** | 32 |
| **Target Variable** | is_canceled |

### Target Values

- **0** → Booking Not Canceled
- **1** → Booking Canceled

---

# ⚙️ Project Workflow

```
Dataset
   ↓
Data Cleaning
   ↓
Feature Engineering
   ↓
EDA
   ↓
Encoding
   ↓
Scaling
   ↓
Train/Test Split
   ↓
Model Training
   ↓
Model Evaluation
   ↓
Deployment
```

---

# 🧹 Data Cleaning

The following preprocessing steps were applied:

### Missing Values

- Filled **children** using Median.
- Filled **country** using Mode.
- Filled **agent** with 0.
- Dropped **company** because it contained too many missing values.

### Duplicate Records

- Removed duplicated rows.

### Invalid Data

- Removed bookings where:

```
Adults + Children + Babies = 0
```

- Removed negative ADR values.
- Removed extreme ADR outliers.

---

# 🔧 Feature Engineering

Created new features:

- Total Guests
- Total Nights
- Total Stay Cost
- Same Room Indicator

Applied:

- Cyclical Encoding for:
  - arrival_date_month

- Frequency Encoding for:
  - Country
  - Agent

- One-Hot Encoding for categorical features.

---

# 🤖 Machine Learning Models

The following models were trained:

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- XGBoost
- ExtraTreesClassifier
- GradientBoostingClassifier
- HistGradientBoostingClassifier
- AdaBoostClassifier
- VotingClassifier
- StackingClassifier
- BaggingClassifier
- GaussianNB

---

# 📈 Model Evaluation

Evaluation Metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC

The best-performing model was selected based on these metrics.

---

# 🛠 Technologies Used

### Programming Language

- Python

### Libraries

- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Plotly
- Streamlit

### Development Environment

- Jupyter Notebook
- VS Code

### Version Control

- GitHub

---

# 🚀 Deployment

The trained model was deployed using **Streamlit**.

### Features of the Web Application

- User-friendly interface
- Real-time prediction
- Dynamic Dashboard
- Interactive Charts

---

# 📊 Results

The model successfully predicts whether a reservation is likely to be canceled.

The deployed application allows users to:

- Enter booking information
- Predict cancellation status
- Explore booking statistics through dashboards

---

# 🔮 Future Improvements

- Hyperparameter Optimization
- Cross Validation
- Explainable AI (SHAP)
- Deep Learning Models
- Real-Time Database Integration
- Cloud Deployment

---

# 📌 Conclusion

This project demonstrates a complete end-to-end Machine Learning pipeline, starting from data preprocessing and exploratory analysis to model training, evaluation, and deployment. The developed system helps hotels identify bookings that are likely to be canceled, enabling better planning and improved revenue management.

---

# 👥 Team Members

- Marwa Al Badawy Mohamed Mabrouk
- Nada Mohamed Kamal ElAshry

---

# 👨‍🏫 Course

Machine Learning for Data Analysis

### Instructor

Eng. Hossam Fakher
````
