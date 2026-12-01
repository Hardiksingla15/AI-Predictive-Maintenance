
# ============================================================
# AI-BASED PREDICTIVE MAINTENANCE SYSTEM
# Main Dashboard: Random Forest
# Model Comparison: RF vs ANN vs Logistic Regression
# ============================================================

import streamlit as st
import pandas as pd
import joblib
import os

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Predictive Maintenance System",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_DIR = "dashboard_models"


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background-color: #F4F7FB;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #172B4D;
}

.hero {
    background: linear-gradient(120deg, #102A43, #1769AA);
    padding: 30px;
    border-radius: 16px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 32px;
    margin-bottom: 8px;
}

.hero p {
    color: #D9EAF7;
    margin: 0;
    font-size: 15px;
}

.section-title {
    color: #175A8C;
    font-size: 22px;
    font-weight: 700;
    margin: 20px 0 15px 0;
}

.info-card {
    background: white;
    border: 1px solid #E1E8F0;
    padding: 22px;
    border-radius: 13px;
    box-shadow: 0 2px 8px rgba(20,40,70,0.04);
}

.info-label {
    color: #718096;
    font-size: 13px;
}

.info-value {
    color: #102A43;
    font-size: 28px;
    font-weight: 750;
    margin-top: 7px;
}

.normal-card {
    background: #E7F7EF;
    border: 1px solid #B7E4CA;
    padding: 22px;
    border-radius: 13px;
    color: #16794A;
}

.risk-card {
    background: #FDECEC;
    border: 1px solid #F5B8B8;
    padding: 22px;
    border-radius: 13px;
    color: #B42318;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E1E8F0;
    padding: 15px;
    border-radius: 12px;
}

div.stButton > button {
    background: #1769AA;
    color: white;
    border-radius: 9px;
    border: none;
    min-height: 46px;
    font-weight: 650;
}

div.stButton > button:hover {
    background: #124F80;
    color: white;
}

.footer {
    text-align: center;
    color: #718096;
    font-size: 12px;
    padding-top: 30px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODELS ----------------

@st.cache_resource
def load_models():

    rf = joblib.load(
        os.path.join(MODEL_DIR, "random_forest.joblib")
    )

    ann = joblib.load(
        os.path.join(MODEL_DIR, "ann_model.joblib")
    )

    lr = joblib.load(
        os.path.join(MODEL_DIR, "logistic_regression.joblib")
    )

    rf_threshold = joblib.load(
        os.path.join(MODEL_DIR, "rf_threshold.joblib")
    )

    ann_threshold = joblib.load(
        os.path.join(MODEL_DIR, "ann_threshold.joblib")
    )

    lr_threshold = joblib.load(
        os.path.join(MODEL_DIR, "lr_threshold.joblib")
    )

    return rf, ann, lr, rf_threshold, ann_threshold, lr_threshold


try:
    rf, ann, lr, rf_threshold, ann_threshold, lr_threshold = load_models()

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# ---------------- SIDEBAR NAVIGATION ----------------

st.sidebar.title("⚙️ Industrial AI")
st.sidebar.caption("Predictive Maintenance System")

page = st.sidebar.radio(
    "Navigation",
    ["Main Dashboard", "Model Comparison"]
)

st.sidebar.divider()
st.sidebar.success("Models loaded successfully")


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>⚙️ Predictive Maintenance System</h1>
    <p>AI-powered industrial machine failure prediction
    and maintenance decision support</p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# PAGE 1: MAIN DASHBOARD
# ============================================================

if page == "Main Dashboard":

    st.markdown(
        '<div class="section-title">MAIN MACHINE MONITORING</div>',
        unsafe_allow_html=True
    )

    # PRIMARY MODEL INFORMATION

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
            <div class="info-label">PRIMARY PREDICTION MODEL</div>
            <div class="info-value">Random Forest</div>
            <div class="info-label">
                Ensemble Machine Learning Algorithm
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="info-card">
            <div class="info-label">OPTIMIZED DECISION THRESHOLD</div>
            <div class="info-value">{rf_threshold:.4f}</div>
            <div class="info-label">
                Validation threshold selected using F2 score
            </div>
        </div>
        """, unsafe_allow_html=True)


    # SENSOR INPUTS

    st.markdown(
        '<div class="section-title">🔧 MACHINE SENSOR INPUTS</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter the machine's operating conditions to evaluate "
        "its failure risk."
    )

    with st.container(border=True):

        col1, col2, col3 = st.columns(3)

        with col1:

            machine_type = st.selectbox(
                "Machine Type",
                ["H", "L", "M"]
            )

            air_temp = st.number_input(
                "Air Temperature (K)",
                min_value=295.0,
                max_value=305.0,
                value=300.0,
                step=0.1
            )

        with col2:

            process_temp = st.number_input(
                "Process Temperature (K)",
                min_value=305.0,
                max_value=315.0,
                value=310.0,
                step=0.1
            )

            rotational_speed = st.number_input(
                "Rotational Speed (rpm)",
                min_value=1000,
                max_value=3000,
                value=1500
            )

        with col3:

            torque = st.number_input(
                "Torque (Nm)",
                min_value=3.0,
                max_value=80.0,
                value=40.0,
                step=0.1
            )

            tool_wear = st.number_input(
                "Tool Wear (min)",
                min_value=0,
                max_value=300,
                value=100
            )

        predict_button = st.button(
            "🔍 ANALYZE MACHINE CONDITION",
            type="primary",
            use_container_width=True
        )


    # RANDOM FOREST PREDICTION

    if predict_button:

        type_mapping = {
            "H": 0,
            "L": 1,
            "M": 2
        }

        input_data = pd.DataFrame([{
            "Type": type_mapping[machine_type],
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": rotational_speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear
        }])

        score = float(
            rf.predict_proba(input_data)[0][1]
        )

        prediction = (
            "Failure Risk"
            if score >= rf_threshold
            else "Normal"
        )

        st.session_state["rf_result"] = {
            "score": score,
            "prediction": prediction,
            "input": input_data
        }


    # DISPLAY PERSISTENT RESULT

    if "rf_result" in st.session_state:

        result = st.session_state["rf_result"]

        score = result["score"]
        prediction = result["prediction"]

        st.divider()

        st.markdown(
            '<div class="section-title">📊 MACHINE PREDICTION RESULT</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Failure Score",
                f"{score:.2%}"
            )

            st.progress(score)

            st.caption(
                f"Optimized decision threshold: {rf_threshold:.4f}"
            )

        with col2:

            st.metric(
                "Decision Threshold",
                f"{rf_threshold:.2%}"
            )

            st.metric(
                "Prediction",
                prediction
            )


        # HEALTH STATUS

        if prediction == "Failure Risk":

            st.markdown("""
            <div class="risk-card">
                <h3 style="color:#B42318;">
                    ⚠️ POTENTIAL MACHINE FAILURE
                </h3>
                <p>
                    Random Forest has detected a failure-risk signal.
                    A physical inspection is recommended.
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.subheader("🛠️ Recommended Maintenance Actions")

            st.write("1. Inspect the machine operating conditions.")
            st.write("2. Check torque, speed and tool wear.")
            st.write("3. Schedule a preventive maintenance inspection.")
            st.write("4. Review sensor readings before resuming operation.")

        else:

            st.markdown("""
            <div class="normal-card">
                <h3 style="color:#16794A;">
                    ✓ NORMAL OPERATING CONDITION
                </h3>
                <p>
                    Random Forest has not detected a failure-risk signal
                    above the selected threshold.
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.subheader("🛠️ Recommended Maintenance Actions")

            st.write("1. Continue routine maintenance.")
            st.write("2. Monitor sensor readings regularly.")
            st.write("3. Follow the scheduled inspection plan.")


        with st.expander("View submitted sensor readings"):

            st.dataframe(
                result["input"],
                use_container_width=True,
                hide_index=True
            )

        st.caption(
            "Note: This is a model-based prediction, not a confirmed "
            "machine diagnosis. Actual maintenance decisions require "
            "physical inspection and engineering judgment."
        )

    else:

        st.info(
            "Enter sensor readings and click Analyze Machine Condition "
            "to generate a prediction."
        )


# ============================================================
# PAGE 2: MODEL COMPARISON
# ============================================================

elif page == "Model Comparison":

    st.markdown(
        '<div class="section-title">📈 MODEL PERFORMANCE COMPARISON</div>',
        unsafe_allow_html=True
    )

    comparison_path = os.path.join(
        MODEL_DIR,
        "final_model_comparison.csv"
    )

    if os.path.exists(comparison_path):

        comparison_df = pd.read_csv(comparison_path)

        st.write(
            "Compare the performance of all three trained models "
            "on the same test dataset."
        )

        st.dataframe(
            comparison_df.style.format({
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1 Score": "{:.4f}",
                "F2 Score": "{:.4f}",
                "PR-AUC": "{:.4f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        # METRIC SELECTION

        available_metrics = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "F2 Score",
            "PR-AUC"
        ]

        selected_metric = st.selectbox(
            "Select Performance Metric",
            available_metrics,
            index=2
        )

        st.subheader(
            f"{selected_metric} Comparison"
        )

        chart_data = comparison_df.set_index("Model")[
            selected_metric
        ]

        st.bar_chart(chart_data)

        # MODEL INTERPRETATION

        best_model = comparison_df.loc[
            comparison_df[selected_metric].idxmax()
        ]

        st.success(
            f"Best model for {selected_metric}: "
            f"{best_model['Model']} "
            f"({best_model[selected_metric]:.4f})"
        )

        st.caption(
            "Note: The best model may differ depending on the metric. "
            "For predictive maintenance, recall and F2 are particularly "
            "important because missed failures can be costly."
        )

    else:

        st.error(
            "final_model_comparison.csv was not found inside "
            "the dashboard_models folder."
        )


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    AI-Based Predictive Maintenance System |
    Machine Learning • Deep Learning • Industrial Analytics
</div>
""", unsafe_allow_html=True)
