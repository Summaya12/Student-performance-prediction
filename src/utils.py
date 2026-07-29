"""
===========================================================
        STUDENT PERFORMANCE PREDICTION SYSTEM
===========================================================

File Name:
    utils.py

Description:
    This file contains helper functions used by the
    Student Performance Prediction project.
===========================================================
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns


def create_directories():
    """
    Create required project directories if they do not exist.
    """

    directories = [
        "models",
        "outputs",
        "reports"
    ]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)


def save_confusion_matrix(confusion_matrix, file_path):
    """
    Save the confusion matrix as an image.
    """

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        confusion_matrix,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title("Student Performance Classification")
    plt.xlabel("Predicted Performance")
    plt.ylabel("Actual Performance")

    plt.tight_layout()
    plt.savefig(file_path)

    plt.close()


def save_actual_vs_predicted(actual, predicted, file_path):
    """
    Create and save Actual vs Predicted graph.
    """

    plt.figure(figsize=(8, 6))

    plt.scatter(actual, predicted)

    plt.xlabel("Actual Final Grade")
    plt.ylabel("Predicted Final Grade")

    plt.title("Actual vs Predicted Student Performance")

    plt.tight_layout()
    plt.savefig(file_path)

    plt.close()