# Employee Performance Predictor using Data Analytics

A beginner-friendly yet industry-oriented machine learning project that predicts whether an employee is likely to be a **high performer** using synthetic HR analytics data.

## Problem Statement
Companies want to understand employee performance so they can:
- identify high performers
- support employees who may need training
- improve promotion decisions
- plan retention and development strategies

Because real HR data is usually private, this project uses **synthetic employee data** to simulate a realistic company environment.

## Why this project is good for students
- beginner-friendly folder structure
- real business use case
- machine learning + analytics + dashboard
- GitHub-ready project for placements and internships

## Tech Stack Chosen
### Selected Option: Intermediate and best for students
- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib / Seaborn
- Joblib
- Streamlit

## Project Architecture
Input employee data -> preprocessing -> feature engineering -> model training -> prediction -> insights dashboard

## Folder Structure
```text
Employee-Performance-Predictor/
├── app.py
├── main.py
├── requirements.txt
├── README.md
├── data/
│   └── employee_performance_data.csv
├── models/
│   ├── performance_model.joblib
│   ├── preprocessor.joblib
│   └── model_features.joblib
├── outputs/
│   ├── metrics.csv
│   ├── confusion_matrix.png
│   ├── avg_performance_by_department.png
│   ├── sample_predictions.csv
│   └── run_summary.csv
├── images/
├── notebooks/
└── src/
    ├── __init__.py
    ├── data_generator.py
    ├── preprocess.py
    ├── model.py
    ├── evaluate.py
    └── pipeline.py
```

## File Explanation
- `main.py` -> runs the full pipeline
- `app.py` -> Streamlit web app for prediction
- `src/data_generator.py` -> creates synthetic HR data
- `src/preprocess.py` -> preprocessing pipeline
- `src/model.py` -> Random Forest model
- `src/evaluate.py` -> saves metrics and graphs
- `src/pipeline.py` -> full training workflow

## Installation
### Windows
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py
streamlit run app.py
```

### Mac / Linux
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py
streamlit run app.py
```

## What the pipeline does
1. generates synthetic employee records
2. creates a performance score
3. converts the score into a binary label
4. trains a Random Forest model
5. evaluates performance
6. saves model artifacts and outputs
7. launches a dashboard for manual prediction

## Expected Outputs
- synthetic dataset CSV
- confusion matrix image
- department performance chart
- metrics CSV
- sample predictions CSV
- trained model files

## Virtual Simulation
This project simulates a company where HR stores employee information such as department, salary, training hours, attendance, and satisfaction. A calculated `performance_score` is converted into a label. The AI model learns patterns and predicts whether a future employee record is likely to be a high performer.

## Suggested Screenshots
- VS Code project folder
- terminal after running `python main.py`
- dataset preview
- confusion matrix
- Streamlit web app page
- prediction result from the app

## GitHub Repository Suggestion
**Repo name:** `employee-performance-predictor-analytics`

**Description:**
Machine learning + HR analytics project that predicts employee performance using synthetic data, evaluation metrics, and a Streamlit dashboard.

**Tags:**
`machine-learning`, `hr-analytics`, `employee-performance`, `python`, `streamlit`, `scikit-learn`, `data-analytics`, `student-project`

## Proof Building Strategy
### Day-wise progress
- Day 1: setup project structure and environment
- Day 2: build synthetic dataset generator
- Day 3: perform EDA and visualizations
- Day 4: train and evaluate model
- Day 5: build dashboard and upload to GitHub

### Example commit messages
- `setup project folders and requirements`
- `add synthetic hr dataset generator`
- `build preprocessing and model pipeline`
- `add evaluation outputs and charts`
- `add streamlit dashboard`
- `update readme and screenshots`

## Interview Preparation
### Beginner explanation
“This project predicts employee performance from HR-related features like experience, salary, training, attendance, and satisfaction. I used synthetic data, cleaned it, trained a machine learning model, and built a Streamlit app for prediction.”

### Technical explanation
“I designed a binary classification system for employee performance prediction using a synthetic HR dataset. I built a preprocessing pipeline with scaling and one-hot encoding, trained a Random Forest classifier, evaluated it using accuracy and confusion matrix, and deployed a lightweight Streamlit interface for interactive prediction.”

### 10 interview questions
1. Why did you use synthetic data?
2. Why is employee performance prediction useful?
3. Why did you choose Random Forest?
4. What preprocessing was needed?
5. What is one-hot encoding?
6. What is class imbalance?
7. How do you evaluate classification models?
8. What business insights can HR get from this system?
9. How would you improve this project with real data?
10. How would you deploy it in production?

## Future Improvements
- use real anonymized HR dataset
- add employee attrition prediction
- use XGBoost or LightGBM
- add explainability with SHAP
- deploy on cloud
- build role-based HR dashboard

## Troubleshooting
### Problem: `ModuleNotFoundError`
Install dependencies again:
```bash
pip install -r requirements.txt
```

### Problem: Streamlit app says model files are missing
Run training first:
```bash
python main.py
```

### Problem: virtual environment not activating on Windows
Run:
```bash
venv\Scripts\activate
```

### Problem: graphs are not being generated
Make sure `matplotlib` is installed and rerun the pipeline.

## License
You can add an MIT license when uploading to GitHub.


## Web Application UI Upgrade

This project now includes a redesigned Streamlit web interface with:
- modern landing section
- sidebar navigation
- KPI metric cards
- analytics dashboard
- interactive employee prediction form
- dataset preview section

Run the web app with:
```bash
streamlit run app.py
```
