"""
===========================================================
        STUDENT PERFORMANCE PREDICTION SYSTEM
===========================================================

File Name:
    predict.py

Description:
    This program loads the trained Machine Learning model
    and predicts the final grade of a new student.
===========================================================
"""

import os
import joblib
import pandas as pd


# ---------------------------------------------------------
# PROJECT PATH
# ---------------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "student_performance_model.pkl"
)


# ---------------------------------------------------------
# CHECK MODEL
# ---------------------------------------------------------

if not os.path.exists(MODEL_PATH):

    print(
        "\nERROR: Trained model not found!"
    )

    print(
        "\nPlease run:"
    )

    print(
        "python src/train_model.py"
    )

    exit()


# ---------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------

model = joblib.load(
    MODEL_PATH
)

print("\n" + "=" * 60)

print(
    "       STUDENT PERFORMANCE PREDICTION"
)

print("=" * 60)


# ---------------------------------------------------------
# GET USER INPUT
# ---------------------------------------------------------

print(
    "\nEnter Student Information"
)


school = input(
    "School (GP/MS): "
).strip()

sex = input(
    "Sex (M/F): "
).strip()

age = int(
    input(
        "Age: "
    )
)

address = input(
    "Address (U/R): "
).strip()

famsize = input(
    "Family Size (LE3/GT3): "
).strip()

Pstatus = input(
    "Parent Status (T/A): "
).strip()

Medu = int(
    input(
        "Mother Education (0-4): "
    )
)

Fedu = int(
    input(
        "Father Education (0-4): "
    )
)

Mjob = input(
    "Mother Job: "
).strip()

Fjob = input(
    "Father Job: "
).strip()

reason = input(
    "Reason for Choosing School: "
).strip()

guardian = input(
    "Guardian (mother/father/other): "
).strip()

traveltime = int(
    input(
        "Travel Time (1-4): "
    )
)

studytime = int(
    input(
        "Study Time (1-4): "
    )
)

failures = int(
    input(
        "Past Class Failures (0-3): "
    )
)

schoolsup = input(
    "Extra Educational Support (yes/no): "
).strip()

famsup = input(
    "Family Educational Support (yes/no): "
).strip()

paid = input(
    "Extra Paid Classes (yes/no): "
).strip()

activities = input(
    "Extra-Curricular Activities (yes/no): "
).strip()

nursery = input(
    "Attended Nursery School (yes/no): "
).strip()

higher = input(
    "Wants Higher Education (yes/no): "
).strip()

internet = input(
    "Internet Access (yes/no): "
).strip()

romantic = input(
    "Romantic Relationship (yes/no): "
).strip()

famrel = int(
    input(
        "Family Relationship Quality (1-5): "
    )
)

freetime = int(
    input(
        "Free Time (1-5): "
    )
)

goout = int(
    input(
        "Going Out (1-5): "
    )
)

Dalc = int(
    input(
        "Workday Alcohol Consumption (1-5): "
    )
)

Walc = int(
    input(
        "Weekend Alcohol Consumption (1-5): "
    )
)

health = int(
    input(
        "Health (1-5): "
    )
)

absences = int(
    input(
        "Absences: "
    )
)

G1 = int(
    input(
        "First Period Grade (0-20): "
    )
)

G2 = int(
    input(
        "Second Period Grade (0-20): "
    )
)


# ---------------------------------------------------------
# CREATE DATAFRAME
# ---------------------------------------------------------

student_data = pd.DataFrame(

    [
        {

            "school": school,

            "sex": sex,

            "age": age,

            "address": address,

            "famsize": famsize,

            "Pstatus": Pstatus,

            "Medu": Medu,

            "Fedu": Fedu,

            "Mjob": Mjob,

            "Fjob": Fjob,

            "reason": reason,

            "guardian": guardian,

            "traveltime": traveltime,

            "studytime": studytime,

            "failures": failures,

            "schoolsup": schoolsup,

            "famsup": famsup,

            "paid": paid,

            "activities": activities,

            "nursery": nursery,

            "higher": higher,

            "internet": internet,

            "romantic": romantic,

            "famrel": famrel,

            "freetime": freetime,

            "goout": goout,

            "Dalc": Dalc,

            "Walc": Walc,

            "health": health,

            "absences": absences,

            "G1": G1,

            "G2": G2

        }
    ]
)


# ---------------------------------------------------------
# PREDICT
# ---------------------------------------------------------

prediction = model.predict(
    student_data
)


final_grade = prediction[0]


# ---------------------------------------------------------
# DISPLAY RESULT
# ---------------------------------------------------------

print("\n" + "=" * 60)

print(
    "             PREDICTION RESULT"
)

print("=" * 60)

print(
    f"\nPredicted Final Grade: {final_grade:.2f} / 20"
)


if final_grade >= 16:

    performance = "Excellent"

elif final_grade >= 12:

    performance = "Good"

elif final_grade >= 10:

    performance = "Average"

else:

    performance = "Needs Improvement"


print(
    f"Performance Level: {performance}"
)

print("\n" + "=" * 60)