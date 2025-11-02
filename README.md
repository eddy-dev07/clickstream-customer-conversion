## Clickstream Customer Conversion Prediction

This project builds a complete machine learning pipeline to analyze e-commerce clickstream data and predict:

Customer Conversion (Classification)

Expected Revenue (Regression)

Customer Segments (Clustering)

It includes model training notebooks, preprocessing pipelines, and a Streamlit web interface to test real data.
## Project Structure
/data               → training & test data
/notebooks          → model training script
/models             → saved trained models
/streamlit_app      → interactive web app
## Setup
python -m venv .venv
## Dataset
/data/train.csv  
/data/test.csv
## Model Training
python notebooks/modeling.py
# Outputs saved in:
/models/classifier.pkl  
/models/regressor.pkl  
/models/clusterer.pkl
## Run the Web App
streamlit run streamlit_app/app.py
## Key Features
1.Automated preprocessing (imputation, encoding, scaling)
2.Handles class imbalance (SMOTE)
3.Pipeline-based model training & inference
4.Interactive Streamlit dashboard
5.Easy to extend (e.g., tuning, XGBoost, dashboards)
## Goal
Provide a working, explainable machine-learning solution for clickstream-based customer behavior prediction, suitable for academic demonstration or beginners exploring applied ML.