import pandas as pd


def preprocess_input(
    age,
    sex,
    chest_pain,
    resting_bp,
    cholesterol,
    fasting_bs,
    resting_ecg,
    max_hr,
    exercise_angina,
    oldpeak,
    st_slope,
    columns,
):
    """
    Convert user inputs into the exact feature format
    used during model training.
    """

    data = {col: 0 for col in columns}

    # Numerical Features
    data["Age"] = age
    data["RestingBP"] = resting_bp
    data["Cholesterol"] = cholesterol
    data["FastingBS"] = fasting_bs
    data["MaxHR"] = max_hr
    data["Oldpeak"] = oldpeak

    # One-Hot Encoding

    if sex == "Male":
        data["Sex_M"] = 1

    if chest_pain != "ASY":
        data[f"ChestPainType_{chest_pain}"] = 1

    if resting_ecg != "LVH":
        data[f"RestingECG_{resting_ecg}"] = 1

    if exercise_angina == "Yes":
        data["ExerciseAngina_Y"] = 1

    if st_slope != "Down":
        data[f"ST_Slope_{st_slope}"] = 1

    return pd.DataFrame([data])


def get_risk_level(probability):
    """
    Convert probability into a risk category.
    """

    if probability < 0.30:
        return "Low", "#2ECC71"

    elif probability < 0.70:
        return "Moderate", "#F39C12"

    return "High", "#E74C3C"


def generate_summary(
    age,
    sex,
    resting_bp,
    cholesterol,
    fasting_bs,
    max_hr,
    chest_pain,
    resting_ecg,
    exercise_angina,
    oldpeak,
    st_slope,
):
    """
    Create patient summary dataframe.
    """

    return pd.DataFrame(
        {
            "Parameter": [
                "Age",
                "Gender",
                "Resting BP",
                "Cholesterol",
                "Fasting Blood Sugar",
                "Maximum Heart Rate",
                "Chest Pain",
                "Resting ECG",
                "Exercise Angina",
                "Old Peak",
                "ST Slope",
            ],
            "Value": [
                age,
                sex,
                resting_bp,
                cholesterol,
                fasting_bs,
                max_hr,
                chest_pain,
                resting_ecg,
                exercise_angina,
                oldpeak,
                st_slope,
            ],
        }
    )