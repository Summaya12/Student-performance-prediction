"""
===========================================================
        STUDENT PERFORMANCE PREDICTION SYSTEM
===========================================================

File Name:
    train_model.py

Description:
    This program loads the student dataset, preprocesses
    the data, trains a Machine Learning model, evaluates
    the model, and saves the trained model.

Machine Learning Algorithm:
    Random Forest Regressor

Target:
    G3 - Final Student Grade
===========================================================
"""

import os
import sys
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ---------------------------------------------------------
# PROJECT PATH
# ---------------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "student-mat.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "student_performance_model.pkl"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "outputs",
    "actual_vs_predicted.png"
)

REPORT_PATH = os.path.join(
    BASE_DIR,
    "reports",
    "performance_report.txt"
)

# ---------------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("       STUDENT PERFORMANCE PREDICTION SYSTEM")
print("=" * 60)

print("\n[1] Loading Dataset...")

if not os.path.exists(DATA_PATH):

    print("\nERROR: Dataset not found!")

    print(f"\nPlease place your dataset here:")
    print(DATA_PATH)

    sys.exit()

dataset = pd.read_csv(
    DATA_PATH,
    sep=";"
)

print("Dataset Loaded Successfully!")

print("\nFirst 5 Rows:")
print(dataset.head())

# ---------------------------------------------------------
# DATA INFORMATION
# ---------------------------------------------------------

print("\nDataset Information:")
print(dataset.info())

print("\nDataset Shape:")
print(dataset.shape)

print("\nMissing Values:")
print(dataset.isnull().sum())

# ---------------------------------------------------------
# TARGET VARIABLE
# ---------------------------------------------------------

# G3 is the final grade.
# It contains values from 0 to 20.

target_column = "G3"

if target_column not in dataset.columns:

    print(
        f"\nERROR: Target column '{target_column}' not found!"
    )

    sys.exit()

# ---------------------------------------------------------
# REMOVE UNNECESSARY COLUMNS
# ---------------------------------------------------------

# G1 and G2 are previous period grades.
# We keep them because they are useful for prediction.

X = dataset.drop(
    columns=[target_column]
)

y = dataset[target_column]

# ---------------------------------------------------------
# IDENTIFY COLUMNS
# ---------------------------------------------------------

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_columns = X.select_dtypes(
    exclude=["object"]
).columns.tolist()

print("\nCategorical Columns:")
print(categorical_columns)

print("\nNumerical Columns:")
print(numerical_columns)

# ---------------------------------------------------------
# PREPROCESSING
# ---------------------------------------------------------

preprocessor = ColumnTransformer(

    transformers=[

        (
            "categorical",

            OneHotEncoder(
                handle_unknown="ignore"
            ),

            categorical_columns
        ),

        (
            "numerical",

            "passthrough",

            numerical_columns
        )
    ]
)

# ---------------------------------------------------------
# MACHINE LEARNING MODEL
# ---------------------------------------------------------

model = RandomForestRegressor(

    n_estimators=200,

    random_state=42,

    max_depth=None
)

# ---------------------------------------------------------
# COMPLETE PIPELINE
# ---------------------------------------------------------

pipeline = Pipeline(

    steps=[

        (
            "preprocessing",

            preprocessor
        ),

        (
            "model",

            model
        )
    ]
)

# ---------------------------------------------------------
# TRAIN TEST SPLIT
# ---------------------------------------------------------

print("\nSplitting Dataset...")

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42
)

print(
    f"Training Samples: {len(X_train)}"
)

print(
    f"Testing Samples: {len(X_test)}"
)

# ---------------------------------------------------------
# TRAIN MODEL
# ---------------------------------------------------------

print("\nTraining Machine Learning Model...")

pipeline.fit(
    X_train,
    y_train
)

print("Model Training Completed Successfully!")

# ---------------------------------------------------------
# PREDICTIONS
# ---------------------------------------------------------

print("\nMaking Predictions...")

y_pred = pipeline.predict(
    X_test
)

# ---------------------------------------------------------
# MODEL EVALUATION
# ---------------------------------------------------------

mae = mean_absolute_error(
    y_test,
    y_pred
)

mse = mean_squared_error(
    y_test,
    y_pred
)

rmse = mse ** 0.5

r2 = r2_score(
    y_test,
    y_pred
)

print("\n" + "=" * 60)
print("             MODEL PERFORMANCE")
print("=" * 60)

print(
    f"\nMean Absolute Error (MAE): {mae:.2f}"
)

print(
    f"Mean Squared Error (MSE): {mse:.2f}"
)

print(
    f"Root Mean Squared Error (RMSE): {rmse:.2f}"
)

print(
    f"R2 Score: {r2:.2f}"
)

# ---------------------------------------------------------
# SAVE MODEL
# ---------------------------------------------------------

print("\nSaving Model...")

os.makedirs(
    os.path.dirname(MODEL_PATH),
    exist_ok=True
)

joblib.dump(
    pipeline,
    MODEL_PATH
)

print(
    f"Model Saved Successfully:"
)

print(
    MODEL_PATH
)

# ---------------------------------------------------------
# ACTUAL VS PREDICTED GRAPH
# ---------------------------------------------------------

print("\nCreating Performance Graph...")

os.makedirs(
    os.path.dirname(OUTPUT_PATH),
    exist_ok=True
)

plt.figure(
    figsize=(8, 6)
)

plt.scatter(
    y_test,
    y_pred
)

plt.xlabel(
    "Actual Final Grade"
)

plt.ylabel(
    "Predicted Final Grade"
)

plt.title(
    "Actual vs Predicted Student Performance"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH
)

plt.close()

print(
    f"Graph Saved:"
)

print(
    OUTPUT_PATH
)

# ---------------------------------------------------------
# SAVE REPORT
# ---------------------------------------------------------

os.makedirs(
    os.path.dirname(REPORT_PATH),
    exist_ok=True
)

with open(
    REPORT_PATH,
    "w"
) as report:

    report.write(
        "STUDENT PERFORMANCE PREDICTION REPORT\n"
    )

    report.write(
        "=" * 50
    )

    report.write(
        "\n\n"
    )

    report.write(
        f"Mean Absolute Error: {mae:.2f}\n"
    )

    report.write(
        f"Mean Squared Error: {mse:.2f}\n"
    )

    report.write(
        f"Root Mean Squared Error: {rmse:.2f}\n"
    )

    report.write(
        f"R2 Score: {r2:.2f}\n"
    )

print(
    "\nPerformance Report Saved Successfully!"
)

print("\n" + "=" * 60)

print(
    "PROJECT COMPLETED SUCCESSFULLY!"
)

print("=" * 60)