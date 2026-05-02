# Sleep Disorder Detection and Classification

A two-stage machine learning pipeline that detects whether a person has a sleep disorder, then identifies the specific disorder — using lifestyle, physiological, and demographic features.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Two-Stage Architecture](#two-stage-architecture)
- [Dataset](#dataset)
- [Feature Engineering](#feature-engineering)
- [Models](#models)
- [Evaluation Strategy](#evaluation-strategy)
- [Results](#results)
- [Project Structure](#project-structure)
- [Setup and Installation](#setup-and-installation)
- [How to Run](#how-to-run)

---

## Project Overview

Most sleep disorder classifiers treat this as a single multi-class problem — predicting one of several disorder types (or no disorder) in a single step. This approach is dominated by the majority class ("No Disorder") and produces misleading accuracy scores.

This project uses a **two-stage strategy** that mirrors real clinical screening:

1. **Stage 1 (Binary):** Is there *any* sleep disorder present?
2. **Stage 2 (Multi-class):** If yes, *which* disorder is it?

This separation prevents the majority "No Disorder" class from drowning out the signal for rare disorders like Narcolepsy, producing a more clinically meaningful and robust evaluation.

---

## Two-Stage Architecture

```
Input Features
      │
      ▼
┌─────────────────────────────┐
│   Stage 1: Binary Classifier │
│   No Disorder vs. Disorder   │
└─────────────────────────────┘
      │                │
      │ Disorder        │ No Disorder
      ▼                ▼
┌─────────────────┐   STOP
│ Stage 2: Multi- │
│ Class Classifier│
│                 │
│ • Insomnia      │
│ • Sleep Apnea   │
│ • Restless Leg  │
│ • Narcolepsy    │
└─────────────────┘
```

Each stage uses its own train/test split, preprocessor, model comparison, cross-validation, and hyperparameter tuning. Both stages evaluate the same set of models under identical conditions for a fair comparison.

---

## Dataset

| Property | Value |
|---|---|
| File | `expanded_sleep_health_dataset.csv` |
| Total rows | 1,500 |
| Raw features | 13 |
| Features after engineering | 18 |

### Raw Features

| Feature | Type | Description |
|---|---|---|
| Age | Numeric | Age in years (18–80) |
| Gender | Categorical | Male / Female |
| Occupation | Categorical | 15 occupation categories |
| Sleep Duration | Numeric | Hours of sleep per night |
| Quality of Sleep | Numeric | Self-rated quality (1–10) |
| Physical Activity Level | Numeric | Minutes of activity per day |
| Stress Level | Numeric | Self-rated stress (1–10) |
| BMI Category | Categorical | Underweight / Normal / Overweight / Obese |
| Blood Pressure | Text | Parsed into Systolic BP and Diastolic BP |
| Heart Rate | Numeric | Resting BPM |
| Daily Steps | Numeric | Steps per day |
| Sleep Disorder | Target | None / Insomnia / Sleep Apnea / Restless Leg Syndrome / Narcolepsy |

### Class Distribution (Stage 2 — Disorder cases only)

| Disorder | Count |
|---|---|
| Sleep Apnea | 178 |
| Insomnia | 171 |
| Restless Leg Syndrome | 103 |
| Narcolepsy | 87 |

---

## Feature Engineering

Five domain-informed derived features are added before modeling. These capture interactions between raw variables that individual columns miss.

| Feature | Formula | Clinical Rationale |
|---|---|---|
| `BP Ratio` | Systolic BP / Diastolic BP | Pulse pressure proxy; elevated ratio linked to cardiovascular and sleep stress |
| `Sleep Efficiency` | Quality of Sleep / Sleep Duration | High duration with low quality indicates fragmented or disrupted sleep |
| `Active Lifestyle Score` | (Physical Activity Level + Daily Steps / 100) / 2 | Single composite signal for overall physical activity |
| `Stress Sleep Interaction` | Stress Level × Sleep Duration | High stress combined with low sleep duration is a strong disorder indicator |
| `Age Group` | Binned Age (Young Adult / Middle Age / Senior / Elderly) | Captures non-linear age effects on sleep disorder prevalence |

---

## Models

Five classifiers are trained and compared at each stage under identical conditions — same train/test split, same preprocessor, same evaluation metrics.

| Model | Role |
|---|---|
| Dummy Classifier | Baseline — always predicts the majority class |
| Logistic Regression | Linear baseline with class balancing |
| Decision Tree | Interpretable non-linear model |
| Random Forest | Ensemble of bagged trees with balanced subsampling |
| XGBoost | Gradient boosted ensemble (runs if `xgboost` is installed) |

### Preprocessing Pipeline

All preprocessing is applied inside `sklearn.Pipeline` objects — **no data leakage** from imputation or scaling.

```
Numeric columns  →  Median Imputer  →  Standard Scaler  ┐
                                                          ├── ColumnTransformer → Model
Categorical cols →  Mode Imputer    →  OneHotEncoder    ┘
```

Class imbalance is handled at the model level (`class_weight='balanced'` and `balanced_subsample`) rather than by resampling the training data.

---

## Evaluation Strategy

### Why Macro F1, not Accuracy

Plain accuracy is misleading on this dataset. A model that always predicts "No Disorder" achieves ~64% accuracy on Stage 1 without learning anything — the Dummy Classifier baseline demonstrates this exactly.

| Metric | Weights by class size | Use case |
|---|---|---|
| Accuracy | Yes | Balanced datasets only |
| Weighted F1 | Yes | When majority class performance matters more |
| **Macro F1** ✓ | **No** | **All classes equally important** |
| **Balanced Accuracy** ✓ | **No** | **Imbalanced binary and multi-class** |

Macro F1 treats Narcolepsy (87 samples) identically to Sleep Apnea (178 samples). This is clinically appropriate — **missing a rare disorder carries the same cost as missing a common one.**

### Validation Approach

- **80/20 stratified train/test split** — class proportions preserved in both sets
- **5-fold Stratified K-Fold cross-validation** — run on all non-dummy models to detect overfitting
- **GridSearchCV hyperparameter tuning** — both Random Forest and XGBoost tuned on Macro F1 using CV on training data only; test set held out until final evaluation

---

## Results

The notebook produces a full `Final Project Summary` at the end with all metrics printed dynamically. Output includes:

- Per-model metrics table (Accuracy, Balanced Accuracy, Macro F1, Weighted F1, Precision, Recall)
- Confusion matrices for every model at both stages
- ROC curves and Precision-Recall curves (Stage 1 binary)
- 5-fold CV mean and standard deviation for all non-dummy models
- Top-20 feature importances from the tuned Random Forest
- Misclassification pair breakdown showing which disorder types are most commonly confused
- Sample misclassified rows for qualitative inspection

---

## Project Structure

```
.
├── README.md
├── expanded_sleep_health_dataset.csv          # Input dataset
└── sleep_disorder_solid_ml_project.ipynb      # Main notebook
```

### Notebook Sections

| Section | Description |
|---|---|
| Imports | All dependencies with graceful XGBoost fallback |
| Load & Clean | CSV loading, blood pressure parsing, dtype enforcement |
| Feature Engineering | Five derived features with clinical rationale |
| Exploratory Data Analysis | Class distributions, numeric distributions, boxplots, correlation heatmap, pairplot |
| Metric Justification | Why Macro F1 and Balanced Accuracy are chosen over accuracy |
| Stage 1 — Binary | Model training, evaluation, ROC/PR curves, cross-validation |
| Stage 2 — Multi-class | Model training, evaluation, cross-validation |
| Hyperparameter Tuning | GridSearchCV for both Random Forest and XGBoost |
| Feature Importance | Top-20 features from the tuned Random Forest |
| Error Analysis | Misclassification pairs and sample inspection |
| Final Summary | Dynamic metrics summary across all stages and models |

---

## Setup and Installation

**Requirements:** Python 3.8+

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyterlab
pip install xgboost   # optional — notebook runs without it
```

Place `expanded_sleep_health_dataset.csv` in the same directory as the notebook.

---

## How to Run

```bash
jupyter lab sleep_disorder_solid_ml_project.ipynb
```

Run all cells top to bottom (`Kernel → Restart & Run All`).

The notebook is fully reproducible — all random operations use `random_state=42`.
