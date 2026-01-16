Heart Disease Risk Prediction System with Flask Deployment
Project Overview

This project implements a complete end-to-end Heart Disease Risk Prediction System for CHUB (Centre Hospitalier Universitaire de Butare). The system uses machine learning techniques to predict a patient’s heart disease risk level based on routinely collected clinical, demographic, and diagnostic data. The solution includes data exploration, preprocessing, model training and evaluation, and deployment as a Flask-based web application with a user-friendly frontend.

The predicted risk levels are classified into five categories:

0 – No Disease

1 – Very Mild

2 – Mild

3 – Severe

4 – Immediate Danger

Project Objectives

To analyze and understand the heart disease dataset using Exploratory Data Analysis (EDA)

To build robust preprocessing pipelines for numerical and categorical features

To train, tune, and compare multiple machine learning classification models

To select the best-performing model based on objective evaluation metrics

To deploy the final model using Flask with a REST API

To provide a responsive web interface for clinical decision support

Dataset Description

The dataset contains 5,000 patient records, each described by 13 input features and one multi-class target variable. The features include age, blood pressure, cholesterol, ECG results, exercise test outcomes, chest pain type, number of affected vessels, and thalassemia status.

The target variable represents five heart disease diagnosis categories ranging from no disease to immediate danger.

System Architecture

The system is organized into two main components:

1. Backend (Flask API)

Loads the trained machine learning model and preprocessing pipeline

Exposes a REST endpoint /api/predict for inference

Returns predicted class, confidence score, and per-class probabilities

2. Frontend (HTML, CSS, JavaScript)

Provides a single-page interface for medical staff

Collects patient input data

Sends requests to the Flask API

Displays prediction results with confidence values

Project Structure
heart_disease_risk_system/

Model Development

Multiple classification models were trained and evaluated using GridSearchCV:

Artificial Neural Network (MLP)

Random Forest

Support Vector Machine (SVM)

K-Nearest Neighbors (KNN)

Gradient Boosting

Each model was assessed using cross-validation accuracy, training accuracy, testing accuracy, and overfitting gap. The Random Forest model was selected as the best-performing model due to its strong generalization performance and interpretability.

Model Evaluation

The final model evaluation included:

Classification report (precision, recall, F1-score for all five classes)

Confusion matrix visualization

Per-class clinical interpretation

Feature importance analysis

The results demonstrated reliable identification of high-risk patients, which is critical for clinical decision-making.

Deployment

The trained model and preprocessing pipeline were saved and deployed using Flask. The deployment artifacts include:

best_heart_disease_model.pkl

feature_columns.txt

class_names.txt

The Flask application serves both the API and the frontend interface, enabling real-time predictions through a web browser.

Installation and Setup
1. Create and Activate Virtual Environment
python -m venv venv
venv\Scripts\activate
2. Install Dependencies
pip install -r backend/requirements.txt
3. Run the Application
cd backend
python app.py

Open a browser and navigate to:

http://127.0.0.1:5000
Usage

Enter patient clinical data into the web form

Submit the data for prediction

View the predicted heart disease risk level

Review confidence score and per-class probabilities