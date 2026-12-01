# ⚙️ AI-Based Predictive Maintenance System

An ML-based machine failure prediction system that evaluates machine sensor readings using trained classification models and provides an interactive dashboard for assessing failure risk.

## 📌 Overview

Predictive maintenance aims to identify potential machine failures before they occur, helping reduce unexpected downtime and supporting better maintenance planning.

This project uses machine sensor data to train, evaluate, and compare machine learning models for failure prediction. It also includes a Streamlit dashboard where users can input operating conditions and view model predictions.

## 🎯 Objectives

- Predict potential machine failures using sensor parameters.
- Explore and compare different machine learning algorithms.
- Address class imbalance in failure data.
- Evaluate models using multiple classification metrics.
- Optimize classification thresholds.
- Analyze model behavior using SHAP explainability.
- Develop an interactive dashboard for machine failure risk assessment.

## 📊 Dataset

**Dataset:** AI4I 2020 Predictive Maintenance Dataset

The dataset contains machine operating parameters and failure labels.

### Input Features

| Feature | Description | Unit |
|---|---|---|
| Type | Machine quality/type category | Categorical |
| Air Temperature | Ambient air temperature | Kelvin (K) |
| Process Temperature | Machine process temperature | Kelvin (K) |
| Rotational Speed | Machine rotational speed | RPM |
| Torque | Rotational torque | Nm |
| Tool Wear | Tool wear duration | Minutes |

### Target Variable

`Machine failure`

- `0` — No failure
- `1` — Failure

UDI and Product ID were excluded from model training as identifiers.

## 🧠 Machine Learning Models

The project explored and compared:

- Logistic Regression
- Random Forest
- Artificial Neural Network (ANN)
- Multiple ANN architectures
- Gradient Boosting experiments

### Model Evaluation Metrics

| Metric | Purpose |
|---|---|
| Accuracy | Overall prediction correctness |
| Precision | Reliability of predicted failure alerts |
| Recall | Ability to detect actual failures |
| F1 Score | Balance between precision and recall |
| F2 Score | Greater emphasis on recall |
| PR-AUC | Precision-recall performance under class imbalance |

## 📈 Original Model Comparison

The following results are from the initial model comparison on the test set.

| Model | Accuracy | Precision | Recall | F1 | F2 | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 94.55% | 33.33% | 60.29% | 0.4293 | 0.5190 | 0.3818 |
| Random Forest | 96.25% | 47.20% | 86.76% | 0.6114 | 0.7431 | 0.7853 |
| ANN (Original) | 93.45% | 32.00% | 82.35% | 0.4609 | 0.6264 | 0.6735 |

## 🚀 Improved ANN Experiment

Further experiments explored different neural network architectures and classification thresholds.

The final improved ANN architecture:

**128 → 64 → 32 → 16 → 8**

| Metric | Final Test Result |
|---|---:|
| Accuracy | 97.90% |
| Precision | 68.57% |
| Recall | 70.59% |
| F1 Score | 0.6957 |
| F2 Score | 0.7018 |
| PR-AUC | 0.7311 |
| Selected Threshold | 0.64 |

### Confusion Matrix

| | Predicted Normal | Predicted Failure |
|---|---:|---:|
| Actual Normal | 1,910 | 22 |
| Actual Failure | 20 | 48 |

The final ANN was evaluated with a tuned threshold selected using validation data. Its results are reported separately from the original model comparison.

## ⚖️ Class Imbalance Handling

Machine failures are comparatively rare in the dataset.

To improve minority-class representation during training, balancing/oversampling techniques were explored.

The balanced ANN training distribution in the final experiment:

| Class | Samples |
|---|---:|
| Normal (0) | 7,729 |
| Failure (1) | 7,729 |

Balancing was applied to the training data rather than the test data.

## 🔍 Explainability — SHAP

SHAP was used to understand how features influence model predictions.

Explainability analysis included:

- SHAP Summary (Beeswarm) Plot
- SHAP Feature Importance
- Individual Prediction Waterfall Plot

The analysis explored the influence of features such as torque, rotational speed, tool wear, air temperature, process temperature, and machine type.

## 🖥️ Interactive Dashboard

The Streamlit dashboard allows users to:

- Select machine type.
- Enter air temperature.
- Enter process temperature.
- Enter rotational speed.
- Enter torque.
- Enter tool wear.
- Generate machine failure risk predictions.
- Compare model outputs.
- View model failure scores and decision thresholds.
- View an overall model-agreement assessment.
- Receive a model-based maintenance advisory.

## 🛠️ Tech Stack

- **Python**
- **Pandas**
- **NumPy**
- **Scikit-learn**
- **Artificial Neural Networks**
- **Random Forest**
- **Logistic Regression**
- **Gradient Boosting**
- **SHAP**
- **Streamlit**
- **Joblib**
- **Matplotlib / Seaborn**

## ▶️ Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/AI-Predictive-Maintenance.git
```

### 2. Navigate into the project

```bash
cd AI-Predictive-Maintenance
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the dashboard

```bash
streamlit run app.py
```

## 📁 Project Structure

```text
AI-Predictive-Maintenance/
│
├── app.py
├── requirements.txt
├── .gitignore
├── README.md
│
└── dashboard_models/
    ├── ann_model.joblib
    ├── ann_threshold.joblib
    ├── random_forest.joblib
    ├── rf_threshold.joblib
    ├── logistic_regression.joblib
    ├── lr_threshold.joblib
    └── final_model_comparison.csv
```

## ⚠️ Limitations

- The project uses a dataset rather than live industrial sensor streams.
- Performance on real-world machines may differ from test results.
- Sensor inputs are manually entered in the dashboard.
- The model provides risk estimates, not guaranteed failure diagnoses.
- Real-world deployment requires further validation and monitoring.

## 🔮 Future Scope

- Live IoT sensor integration.
- Real-time data ingestion.
- Historical machine-condition tracking.
- Automated alert and notification system.
- Time-series predictive maintenance models.
- Validation on real industrial machinery.
- Cost-sensitive threshold optimization.

## 👨‍💻 Author

**Hardik Singla**

Computer Science Engineering Student


> This project is developed for academic and learning purposes. Predictions should not replace professional inspection or operational maintenance decisions.
