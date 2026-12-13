
import streamlit as st
import sys
from pathlib import Path
import pandas as pd
import plotly.express as px

# Project imports
sys.path.append(str(Path(__file__).parent))

from database.db import (
    create_table,
    save_test,
    get_history,
    get_statistics
)
from health.predict import predict_health
from identity.ocr import extract_text
from identity.verify import verify_name


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="AI Health & Identity",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize database
create_table()

# Load CSS
css_path = Path(__file__).parent / "assets" / "style.css"

if css_path.exists():
    st.markdown(
        f"<style>{css_path.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True
    )


# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title("🏥 AI HEALTH AI")
st.sidebar.caption("Intelligent Health & Identity Platform")
st.sidebar.divider()

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Dashboard",
        "Health Detection",
        "Identity Detection",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.success("System Status: Running")
st.sidebar.caption("Academic project | Educational use")


# --------------------------------
# DASHBOARD
# --------------------------------

if page == "Dashboard":

    st.title("🏥 AI Health & Identity Dashboard")

    st.write(
        "Welcome to your AI-powered Health and Identity "
        "Detection academic project."
    )

    # Get statistics from SQLite
    stats = get_statistics()

    health_count = stats.get("Health Detection", 0)
    identity_count = stats.get("Identity Detection", 0)
    total_count = health_count + identity_count

    # Dashboard metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Health Tests", health_count)

    with col2:
        st.metric("Identity Tests", identity_count)

    with col3:
        st.metric("Total Tests", total_count)

    st.divider()

    # Recent test history
    st.subheader("📋 Recent Test History")

    history = get_history()

    if history:

        history_df = pd.DataFrame(
            history,
            columns=[
                "ID",
                "Module",
                "Result",
                "Probability",
                "Date"
            ]
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info(
            "No test history available. "
            "Run a health or identity test first."
        )

    st.divider()

    # Test activity chart
    st.subheader("📊 Test Activity")

    if total_count > 0:

        activity_df = pd.DataFrame({
            "Module": [
                "Health Detection",
                "Identity Detection"
            ],
            "Tests": [
                health_count,
                identity_count
            ]
        })

        fig = px.bar(
            activity_df,
            x="Module",
            y="Tests",
            color="Module",
            title="Number of Tests by Module"
        )

        fig.update_layout(
            paper_bgcolor="#142238",
            plot_bgcolor="#142238",
            font_color="white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:
        st.info("Your activity chart will appear after your first test.")

    st.divider()

    # Project modules
    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.subheader("🩺 Health Detection")
            st.write(
                "Educational diabetes-risk estimation "
                "using a machine learning model."
            )
            st.info("Technology: Random Forest")

    with col2:
        with st.container(border=True):
            st.subheader("🪪 Identity Detection")
            st.write(
                "Extract text from fictional sample identity "
                "documents using OCR."
            )
            st.info("Technology: OpenCV + Tesseract OCR")


# --------------------------------
# HEALTH DETECTION
# --------------------------------

elif page == "Health Detection":

    st.title("🩺 Health Risk Detection")

    st.warning(
        "Educational demonstration only. This model is not "
        "clinically validated and cannot diagnose diabetes."
    )

    col1, col2 = st.columns(2)

    with col1:

        pregnancies = st.number_input(
            "Pregnancies", 0, 20, 1
        )

        glucose = st.number_input(
            "Glucose", min_value=0.0, value=120.0
        )

        bp = st.number_input(
            "Blood Pressure", min_value=0.0, value=70.0
        )

        skin = st.number_input(
            "Skin Thickness", min_value=0.0, value=20.0
        )

    with col2:

        insulin = st.number_input(
            "Insulin", min_value=0.0, value=80.0
        )

        bmi = st.number_input(
            "BMI", min_value=0.0, value=25.5
        )

        pedigree = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0,
            value=0.5
        )

        age = st.number_input(
            "Age", 1, 120, 25
        )

    if st.button("Analyse Health Data"):

        values = [
            pregnancies,
            glucose,
            bp,
            skin,
            insulin,
            bmi,
            pedigree,
            age
        ]

        try:

            result, probability = predict_health(values)

            # Save result in SQLite
            save_test(
                "Health Detection",
                "Positive" if result == 1 else "Negative",
                float(probability)
            )

            st.subheader("Analysis Result")

            st.metric(
                "Model Estimated Probability",
                f"{probability * 100:.2f}%"
            )

            if result == 1:

                st.warning(
                    "The model classified this sample as positive."
                )

            else:

                st.success(
                    "The model classified this sample as negative."
                )

            st.progress(float(probability))

            st.caption(
                "Educational model output only. "
                "This is not a medical diagnosis."
            )

            st.success("Test result saved to database.")

        except Exception as e:

            st.error(f"Prediction error: {e}")


# --------------------------------
# IDENTITY DETECTION
# --------------------------------

elif page == "Identity Detection":

    st.title("🪪 Identity Document Detection")

    st.info(
        "Upload a fictional sample identity card for OCR testing. "
        "Do not upload real identity documents."
    )

    uploaded_file = st.file_uploader(
        "Upload Sample Document",
        type=["png", "jpg", "jpeg"]
    )

    entered_name = st.text_input(
        "Enter sample name to compare"
    )

    if uploaded_file is not None:

        st.image(
            uploaded_file,
            caption="Sample Document",
            width=350
        )

        if st.button("Extract and Compare"):

            try:

                extracted_text = extract_text(
                    uploaded_file.getvalue()
                )

                st.subheader("Extracted Text")

                st.text_area(
                    "OCR Result",
                    extracted_text,
                    height=180
                )

                if entered_name.strip():

                    result = verify_name(
                        extracted_text,
                        entered_name
                    )

                    # Save identity result in SQLite
                    save_test(
                        "Identity Detection",
                        result,
                        None
                    )

                    if result == "Name Match":

                        st.success(
                            "Name found in extracted text."
                        )

                    else:

                        st.warning(
                            "Name not found in extracted text."
                        )

                    st.success("Test result saved to database.")

                else:

                    st.warning("Enter a sample name.")

                st.caption(
                    "OCR text matching does not authenticate "
                    "a document or establish identity ownership."
                )

            except Exception as e:

                st.error(f"OCR Error: {e}")


# --------------------------------
# ABOUT PROJECT
# --------------------------------

elif page == "About Project":

    st.title("📘 About This Project")

    st.write(
        "AI-Powered Health and Identity Detection is an "
        "academic demonstration combining machine learning "
        "and optical character recognition."
    )

    st.subheader("Technologies Used")

    st.markdown("""
    - Python 3.11
    - Streamlit
    - Pandas and NumPy
    - Scikit-learn
    - Random Forest
    - OpenCV
    - Tesseract OCR
    - SQLite Database
    - Plotly
    """)

    st.info(
        "The health module is for educational experimentation. "
        "The identity module performs OCR and text matching only."
    )
