"""
===========================================================
        STUDENT PERFORMANCE PREDICTION SYSTEM
===========================================================

Project:
    Student Performance Prediction using Machine Learning

Developer:
    Your Name

Description:
    This AI system predicts a student's final academic
    performance using Machine Learning.

Model:
    Random Forest Regressor
===========================================================
"""

import os
import sys


def show_menu():

    print("\n" + "=" * 60)

    print(
        "       STUDENT PERFORMANCE PREDICTION SYSTEM"
    )

    print("=" * 60)

    print(
        "\n1. Train Machine Learning Model"
    )

    print(
        "2. Predict Student Performance"
    )

    print(
        "3. Exit"
    )

    print("=" * 60)


def main():

    while True:

        show_menu()

        choice = input(
            "\nEnter your choice: "
        )

        if choice == "1":

            print(
                "\nStarting Model Training..."
            )

            os.system(
                "python src/train_model.py"
            )

        elif choice == "2":

            print(
                "\nStarting Prediction System..."
            )

            os.system(
                "python src/predict.py"
            )

        elif choice == "3":

            print(
                "\nThank you for using the system!"
            )

            sys.exit()

        else:

            print(
                "\nInvalid choice!"
            )

            print(
                "Please select 1, 2, or 3."
            )


if __name__ == "__main__":

    main()