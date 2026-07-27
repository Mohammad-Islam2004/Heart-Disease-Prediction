# ==========================================================
# SECTION 1 : IMPORT LIBRARIES
# ==========================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from datetime import datetime
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.enums import TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.units import inch
from io import BytesIO

from utils import (
    preprocess_input,
    get_risk_level,
    generate_summary
)

# ==========================================================
# SECTION 1 : PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# SECTION 2 : LOAD CSS
# ==========================================================

with open("assets/style.css") as css:
    st.markdown(
        f"<style>{css.read()}</style>",
        unsafe_allow_html=True
    )


# ==========================================================
# SECTION 2 : LOAD MODEL FILES
# ==========================================================

try:
    model = joblib.load("modal.pkl")
    scaler = joblib.load("scaler.pkl")
    columns = joblib.load("columns.pkl")

except Exception as e:

    st.error(f"Error loading model files:\n{e}")
    st.stop()

# ==========================================================
# SECTION 3 : HERO BANNER
# ==========================================================

st.markdown(
    """
    <div class="hero">
        <h1>❤️ Heart Disease Prediction Dashboard</h1>
        <p>
            AI-Powered Clinical Decision Support System
        </p>
        <hr style="border:1px solid rgba(255,255,255,0.3); width:100%;">
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("<br>", unsafe_allow_html=True)



# ==========================================================
# SECTION 5 : PATIENT INFORMATION
# ==========================================================

st.markdown(
    """
    <h2 class="section-title">
        👤 Patient Information
    </h2>
    """,
    unsafe_allow_html=True
)

with st.container():

    col1, col2 = st.columns(2)

    # =============================================
    # LEFT COLUMN
    # =============================================

    with col1:

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=40,
            step=1,
            help="Enter patient's age"
        )

        sex = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        resting_bp = st.number_input(
            "Resting Blood Pressure (mmHg)",
            min_value=50,
            max_value=250,
            value=120
        )

        fasting_bs = st.selectbox(
            "Fasting Blood Sugar (>120 mg/dL)",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        max_hr = st.number_input(
            "Maximum Heart Rate",
            min_value=60,
            max_value=220,
            value=150
        )

    # =============================================
    # RIGHT COLUMN
    # =============================================

    with col2:

        cholesterol = st.number_input(
            "Cholesterol (mg/dL)",
            min_value=0,
            max_value=700,
            value=200
        )

        chest_pain = st.selectbox(
            "Chest Pain Type",
            [
                "ASY",
                "ATA",
                "NAP",
                "TA"
            ],
            help="""
ASY = Asymptomatic

ATA = Atypical Angina

NAP = Non-Anginal Pain

TA = Typical Angina
"""
        )

        resting_ecg = st.selectbox(
            "Resting ECG",
            [
                "LVH",
                "Normal",
                "ST"
            ]
        )

        exercise_angina = st.selectbox(
            "Exercise Induced Angina",
            [
                "No",
                "Yes"
            ]
        )

        st_slope = st.selectbox(
            "ST Slope",
            [
                "Down",
                "Flat",
                "Up"
            ]
        )

# =============================================
# FULL WIDTH
# =============================================

oldpeak = st.slider(
    "Old Peak (ST Depression)",
    min_value=0.0,
    max_value=6.5,
    value=1.0,
    step=0.1
)

st.markdown("<br>", unsafe_allow_html=True)

# =============================================
# ANALYZE BUTTON
# =============================================

predict = st.button(
    "🩺 Analyze Patient",
    use_container_width=True,
    type="primary"
)

st.markdown("---")

# ==========================================================
# SECTION 6 : HEART DISEASE PREDICTION
# ==========================================================

if predict:

    # ---------------------------------------
    # Create Feature DataFrame
    # ---------------------------------------

    input_df = preprocess_input(
        age=age,
        sex=sex,
        chest_pain=chest_pain,
        resting_bp=resting_bp,
        cholesterol=cholesterol,
        fasting_bs=fasting_bs,
        resting_ecg=resting_ecg,
        max_hr=max_hr,
        exercise_angina=exercise_angina,
        oldpeak=oldpeak,
        st_slope=st_slope,
        columns=columns
    )

    # ---------------------------------------
    # Scale Input Features
    # ---------------------------------------

    scaled_input = scaler.transform(input_df)

    # ---------------------------------------
    # Make Prediction
    # ---------------------------------------

    prediction = model.predict(scaled_input)[0]

    probability = model.predict_proba(scaled_input)[0][1]

    # ---------------------------------------
    # Model Confidence
    # ---------------------------------------

    confidence = max(probability, 1 - probability)

    # ---------------------------------------
    # Risk Level
    # ---------------------------------------

    risk_level, risk_color = get_risk_level(probability)

    st.markdown("<br>", unsafe_allow_html=True)

    # ==========================================================
    # SECTION 7 : KPI DASHBOARD
    # ==========================================================

    st.subheader("📊 Prediction Dashboard")

    col1, col2, col3 = st.columns(3)

    # ---------------------------------------------------------
    # Prediction Card
    # ---------------------------------------------------------

    with col1:

        if prediction == 1:

            st.metric(
                label="Prediction",
                value="🔴 High Risk"
            )

        else:

            st.metric(
                label="Prediction",
                value="🟢 Low Risk"
            )

    # ---------------------------------------------------------
    # Probability Card
    # ---------------------------------------------------------

    with col2:

        st.metric(
            label="Risk Probability",
            value=f"{probability * 100:.2f}%"
        )

    # ---------------------------------------------------------
    # Confidence Card
    # ---------------------------------------------------------

    with col3:

        st.metric(
            label="Model Confidence",
            value=f"{confidence * 100:.2f}%"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ==========================================================
    # RISK LEVEL CARD
    # ==========================================================

    if risk_level == "High":
        badge_color = "#DC2626"

    elif risk_level == "Moderate":
        badge_color = "#F59E0B"

    else:
        badge_color = "#10B981"

    st.markdown(
        f"""
        <div style="
            background:{badge_color};
            padding:18px;
            border-radius:15px;
            text-align:center;
            color:white;
            font-size:24px;
            font-weight:bold;
            box-shadow:0px 5px 15px rgba(0,0,0,.25);
        ">
            Overall Risk Level : {risk_level}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # ==========================================================
    # SECTION 8 : RISK GAUGE
    # ==========================================================

    st.subheader("📈 Heart Disease Risk Gauge")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",

            value=probability * 100,

            number={
                "suffix": "%",
                "font": {"size": 40}
            },

            title={
                "text": "Predicted Risk",
                "font": {"size": 24}
            },

            gauge={

                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1
                },

                "bar": {
                    "color": "#EF4444",
                    "thickness": 0.35
                },

                "bgcolor": "white",

                "borderwidth": 2,

                "bordercolor": "#E5E7EB",

                "steps": [

                    {
                        "range": [0, 30],
                        "color": "#22C55E"
                    },

                    {
                        "range": [30, 70],
                        "color": "#FACC15"
                    },

                    {
                        "range": [70, 100],
                        "color": "#EF4444"
                    }

                ],

                "threshold": {
                    "line": {
                        "color": "black",
                        "width": 4
                    },
                    "thickness": 0.8,
                    "value": probability * 100
                }

            }

        )
    )

    fig.update_layout(
        height=450,
        margin=dict(l=20, r=20, t=60, b=20),
        paper_bgcolor="#0F172A",
        font=dict(color="white")
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("---")

    # ==========================================================
    # SECTION 9 : CLINICAL INTERPRETATION
    # ==========================================================

    st.subheader("🩺 AI Clinical Interpretation")

    if prediction == 1:

        st.error(
            """
### 🔴 High Risk Assessment

Based on the information provided, the machine learning model predicts that the patient has a **higher likelihood of heart disease**.

#### Key Observations

- Elevated probability of cardiovascular disease.
- One or more clinical indicators may require further evaluation.
- The prediction is based on patterns learned from historical patient data.

#### Recommended Next Steps

- Schedule a consultation with a cardiologist.
- Consider additional diagnostic tests such as ECG, Echocardiography, or Stress Testing.
- Monitor blood pressure, cholesterol, and blood glucose regularly.
- Follow a heart-healthy lifestyle while awaiting professional evaluation.

> **Note:** This prediction is generated by a Logistic Regression model and is intended to support decision-making. It is **not a medical diagnosis**.
"""
        )

    else:

        st.success(
            """
### 🟢 Low Risk Assessment

Based on the information provided, the machine learning model predicts that the patient currently has a **lower likelihood of heart disease**.

#### Key Observations

- No strong evidence of cardiovascular disease based on the entered values.
- Current health indicators appear comparatively favorable.
- Continue monitoring health periodically.

#### Recommended Next Steps

- Maintain a balanced diet.
- Exercise regularly.
- Schedule routine health check-ups.
- Continue monitoring blood pressure and cholesterol.

> **Note:** A low predicted risk does not guarantee the absence of heart disease. Always consult a healthcare professional if symptoms are present.
"""
        )

    st.markdown("---")

    # ==========================================================
    # SECTION 10 : PATIENT SUMMARY REPORT
    # ==========================================================

    st.subheader("📋 Patient Summary Report")

    summary_df = generate_summary(
        age=age,
        sex=sex,
        resting_bp=resting_bp,
        cholesterol=cholesterol,
        fasting_bs=fasting_bs,
        max_hr=max_hr,
        chest_pain=chest_pain,
        resting_ecg=resting_ecg,
        exercise_angina=exercise_angina,
        oldpeak=oldpeak,
        st_slope=st_slope
    )

    # Display Summary Table
    st.dataframe(
        summary_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # ==========================================================
    # HEALTH INDICATORS
    # ==========================================================

    st.subheader("📊 Key Health Indicators")

    h1, h2, h3 = st.columns(3)

    with h1:

        bp_status = "Normal"

        if resting_bp >= 140:
            bp_status = "High"

        elif resting_bp < 90:
            bp_status = "Low"

        st.metric(
            "Blood Pressure",
            f"{resting_bp} mmHg",
            bp_status
        )

    with h2:

        chol_status = "Normal"

        if cholesterol >= 240:
            chol_status = "High"

        elif cholesterol >= 200:
            chol_status = "Borderline"

        st.metric(
            "Cholesterol",
            f"{cholesterol} mg/dL",
            chol_status
        )

    with h3:

        sugar_status = "Normal"

        if fasting_bs == 1:
            sugar_status = "High"

        st.metric(
            "Fasting Blood Sugar",
            "Positive" if fasting_bs else "Negative",
            sugar_status
        )

    st.markdown("---")

    # ==========================================================
    # SECTION 11 : PERSONALIZED HEALTH RECOMMENDATIONS
    # ==========================================================

    st.subheader("💡 Personalized Health Recommendations")

    if risk_level == "High":

        st.error("### 🔴 High Risk Recommendations")

        recommendations = [
            "🩺 Consult a Cardiologist as soon as possible.",
            "💊 Follow prescribed medications strictly (if any).",
            "🩸 Monitor blood pressure, cholesterol, and blood sugar regularly.",
            "🥗 Follow a low-fat, low-sodium, heart-healthy diet.",
            "🚭 Avoid smoking and alcohol consumption.",
            "🏃 Perform only doctor-approved physical activities.",
            "😴 Get at least 7–8 hours of quality sleep.",
            "📅 Schedule regular cardiac check-ups."
        ]

    elif risk_level == "Moderate":

        st.warning("### 🟡 Moderate Risk Recommendations")

        recommendations = [
            "🥗 Improve your eating habits by reducing saturated fats.",
            "🚶 Exercise for at least 30 minutes daily.",
            "⚖️ Maintain a healthy body weight.",
            "🩺 Monitor blood pressure and cholesterol every few months.",
            "😌 Reduce stress through yoga or meditation.",
            "🚭 Avoid smoking.",
            "💧 Stay hydrated throughout the day."
        ]

    else:

        st.success("### 🟢 Low Risk Recommendations")

        recommendations = [
            "🥦 Continue eating a balanced diet.",
            "🏃 Exercise regularly.",
            "💧 Stay hydrated.",
            "😴 Maintain healthy sleep habits.",
            "🩺 Continue routine health check-ups.",
            "🚭 Avoid smoking and excessive alcohol.",
            "❤️ Maintain your healthy lifestyle."
        ]

    for recommendation in recommendations:
        st.markdown(f"- {recommendation}")

    st.markdown("---")

    # ==========================================================
    # SECTION 12 : PROFESSIONAL PDF REPORT
    # ==========================================================

    st.subheader("📄 Download Medical Report")

    # Create PDF in memory
    buffer = BytesIO()

    doc = SimpleDocTemplate(buffer)
    styles = getSampleStyleSheet()

    title_style = styles["Heading1"]
    title_style.alignment = TA_CENTER
    title_style.textColor = colors.darkred

    heading_style = styles["Heading2"]
    normal_style = styles["BodyText"]

    elements = []

    # ---------------------------------------------------
    # TITLE
    # ---------------------------------------------------

    elements.append(
        Paragraph(
            "Heart Disease Prediction Report",
            title_style
        )
    )

    elements.append(
        Paragraph(
            f"Generated on: {datetime.now().strftime('%d %B %Y %I:%M %p')}",
            normal_style
        )
    )

    elements.append(Spacer(1, 0.25 * inch))

    # ---------------------------------------------------
    # MODEL INFORMATION
    # ---------------------------------------------------

    elements.append(Paragraph("Model Information", heading_style))

    model_table = Table(
        [
            ["Algorithm", "Logistic Regression"],
            ["Dataset", "UCI Heart Disease"],
            ["Features", str(len(columns))],
            ["Preprocessing", "StandardScaler"]
        ],
        colWidths=[180, 250]
    )

    model_table.setStyle(TableStyle([
        ("GRID",(0,0),(-1,-1),1,colors.grey),
        ("BACKGROUND",(0,0),(0,-1),colors.lightgrey),
        ("BACKGROUND",(1,0),(1,-1),colors.whitesmoke),
        ("BOTTOMPADDING",(0,0),(-1,-1),8),
    ]))

    elements.append(model_table)
    elements.append(Spacer(1,0.25*inch))

    # ---------------------------------------------------
    # PATIENT INFORMATION
    # ---------------------------------------------------

    elements.append(Paragraph("Patient Information", heading_style))

    patient_table = Table(
        [
            ["Age", str(age)],
            ["Gender", sex],
            ["Chest Pain", chest_pain],
            ["Resting Blood Pressure", f"{resting_bp} mmHg"],
            ["Cholesterol", f"{cholesterol} mg/dL"],
            ["Fasting Blood Sugar", "Yes" if fasting_bs else "No"],
            ["Maximum Heart Rate", f"{max_hr} bpm"],
            ["Resting ECG", resting_ecg],
            ["Exercise Angina", exercise_angina],
            ["Old Peak", str(oldpeak)],
            ["ST Slope", st_slope],
        ],
        colWidths=[180,250]
    )

    patient_table.setStyle(TableStyle([
        ("GRID",(0,0),(-1,-1),1,colors.grey),
        ("BACKGROUND",(0,0),(0,-1),colors.beige),
        ("BOTTOMPADDING",(0,0),(-1,-1),8),
    ]))

    elements.append(patient_table)
    elements.append(Spacer(1,0.25*inch))

    # ---------------------------------------------------
    # PREDICTION RESULT
    # ---------------------------------------------------

    elements.append(Paragraph("Prediction Result", heading_style))

    prediction_text = "HIGH RISK" if prediction == 1 else "LOW RISK"

    result_table = Table(
        [
            ["Prediction", prediction_text],
            ["Risk Level", risk_level],
            ["Risk Probability", f"{probability*100:.2f}%"],
            ["Model Confidence", f"{confidence*100:.2f}%"],
        ],
        colWidths=[180,250]
    )

    result_table.setStyle(TableStyle([
        ("GRID",(0,0),(-1,-1),1,colors.grey),
        ("BACKGROUND",(0,0),(0,-1),colors.lightgrey),
        ("BOTTOMPADDING",(0,0),(-1,-1),8),
    ]))

    elements.append(result_table)
    elements.append(Spacer(1,0.25*inch))

    # ---------------------------------------------------
    # CLINICAL INTERPRETATION
    # ---------------------------------------------------

    elements.append(Paragraph("Clinical Interpretation", heading_style))

    if prediction == 1:
        interpretation = (
            "The machine learning model predicts a HIGH probability of heart "
            "disease. A consultation with a qualified cardiologist is recommended."
        )
    else:
        interpretation = (
            "The machine learning model predicts a LOW probability of heart "
            "disease. Continue maintaining a healthy lifestyle and attend regular "
            "medical check-ups."
        )

    elements.append(Paragraph(interpretation, normal_style))
    elements.append(Spacer(1,0.25*inch))

    # ---------------------------------------------------
    # RECOMMENDATIONS
    # ---------------------------------------------------

    elements.append(Paragraph("Recommendations", heading_style))

    if prediction == 1:

        recommendations = [
            "Consult a Cardiologist.",
            "Monitor Blood Pressure regularly.",
            "Maintain a heart-healthy diet.",
            "Reduce Cholesterol.",
            "Avoid Smoking and Alcohol.",
            "Follow prescribed medications.",
        ]

    else:

        recommendations = [
            "Exercise regularly.",
            "Eat a balanced diet.",
            "Maintain a healthy weight.",
            "Schedule routine health check-ups.",
            "Monitor blood pressure periodically.",
        ]

    for rec in recommendations:
        elements.append(Paragraph(f"• {rec}", normal_style))

    elements.append(Spacer(1,0.25*inch))

    # ---------------------------------------------------
    # DISCLAIMER
    # ---------------------------------------------------

    elements.append(Paragraph("Medical Disclaimer", heading_style))

    elements.append(
        Paragraph(
            "This report is generated using a Machine Learning model for "
            "educational purposes only. It should not be considered a medical "
            "diagnosis or a replacement for professional healthcare advice.",
            normal_style
        )
    )

    elements.append(Spacer(1,0.3*inch))

    elements.append(
        Paragraph(
            "<b>Generated by Heart Disease Prediction Dashboard</b><br/>"
            "Developed by Islam Khan",
            normal_style
        )
    )

    # ---------------------------------------------------
    # BUILD PDF
    # ---------------------------------------------------

    doc.build(elements)

    pdf = buffer.getvalue()
    buffer.close()

    # ---------------------------------------------------
    # DOWNLOAD BUTTON
    # ---------------------------------------------------

    st.download_button(
        label="📥 Download PDF Report",
        data=pdf,
        file_name="Heart_Disease_Report.pdf",
        mime="application/pdf",
        use_container_width=True
    )

# ==========================================================
# SECTION 13 : FOOTER
# ==========================================================

# ----------------------------------------------------------
# FINAL FOOTER
# ----------------------------------------------------------

st.markdown("---")

st.markdown(
    """
<div style='text-align:center;
padding:10px;
border-radius:12px;
background:#111827;
color:#CBD5E1;
font-size:15px;'>

<h3 style="color:white;">
❤️ Heart Disease Prediction Dashboard
</h3>

<p>
AI-Powered Clinical Decision Support System
</p>

<p>
Developed by <b>Islam Khan</b>
</p>

<p>
Built using <b>Python</b> • <b>Streamlit</b> • <b>Scikit-Learn</b> •
<b>Plotly</b> • <b>ReportLab</b>
</p>

<p style="color:#94A3B8;">
© 2026 All Rights Reserved
</p>

</div>
""",
unsafe_allow_html=True
)