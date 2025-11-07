# Heart Disease Prediction using Logistic Regression

## Overview
This project predicts the likelihood of heart disease using patient health data. It uses logistic regression and random forest classifiers to analyze risk factors and classify outcomes. The goal is to demonstrate a complete machine learning pipeline—from data preprocessing to model evaluation.

## Dataset
- **Source**: [Framingham Heart Study Dataset](https://github.com/plaguedoc000/framingham-heart-study-dataset/blob/main/framingham.csv)
- **Features**:
  - Demographics: Age, Sex
  - Lifestyle: Smoking, Cigarettes per Day
  - Health Metrics: Cholesterol, Blood Pressure, Glucose
- **Target**: `TenYearCHD` (1 = heart disease, 0 = no heart disease)

## Technologies Used
- Python
- pandas, NumPy
- scikit-learn
- matplotlib, seaborn

## Installation
Clone the repo and install dependencies:
```bash
git clone https://github.com/anushh13/Heart-Disease-Prediction-Using-Logistic-Regression-
cd Heart-Disease-Prediction-Using-Logistic-Regression-
pip install -r requirements.txt
python model.py
