import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

FEATURES = ["pclass", "sex", "age", "fare"]

MODEL_PATH = Path(__file__).parent / "model.joblib"


# --------------------------------
# 2. LOAD THE TRAINED ML MODEL
# --------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# --------------------------------
# 3. APPLICATION TITLE
# --------------------------------

st.title("🚢 Titanic Survival Predictor")

st.write(
    "Welcome! This application uses a "
    "Machine Learning model to estimate "
    "the survival probability of a Titanic passenger."
)

st.divider()


# --------------------------------
# 4. USER INPUT SECTION
# --------------------------------

st.subheader("Enter Passenger Details")

pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

sex = st.radio(
    "Gender",
    ["Female", "Male"],
    horizontal=True
)

age = st.slider(
    "Passenger Age",
    min_value=1,
    max_value=80,
    value=30
)

fare = st.slider(
    "Ticket Fare",
    min_value=0.0,
    max_value=500.0,
    value=30.0,
    step=1.0
)


# --------------------------------
# 5. PREDICTION BUTTON
# --------------------------------

if st.button("Predict Survival", type="primary"):

    try:

        model = load_model()

        # Convert gender into numerical value
        sex_value = 1 if sex == "Female" else 0

        # Create input DataFrame
        input_data = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=FEATURES
        )

        # Validate model input features
        if hasattr(model, "feature_names_in_"):
            if list(model.feature_names_in_) != FEATURES:
                raise ValueError(
                    "Model feature order does not match."
                )

        # Make prediction
        prediction = model.predict(input_data)[0]

        # Calculate survival probability
        probabilities = model.predict_proba(input_data)[0]

        survival_chance = probabilities[
            list(model.classes_).index(1)
        ]

        # Display prediction
        st.divider()
        st.subheader("Prediction Result")

        st.metric(
            "Estimated Survival Probability",
            f"{survival_chance:.1%}"
        )

        if prediction == 1:
            st.success(
                "The model predicts: Survived"
            )
        else:
            st.error(
                "The model predicts: Did not survive"
            )

        st.progress(float(survival_chance))

        st.caption(
            "This is an educational prediction based "
            "on historical Titanic passenger data. "
            "It is not a guarantee of survival."
        )

    except FileNotFoundError:
        st.error(
            "Model file is missing. Please check "
            "that model.joblib is in the project folder."
        )

    except Exception as e:
        st.error(
            "Something went wrong. Please check "
            "the model and input data."
        )
        st.info(str(e))


# --------------------------------
# 6. ABOUT THE PROJECT
# --------------------------------

st.divider()

st.subheader("About This Project")

st.write(
    """
    This application uses a Decision Tree Classifier
    developed using the Titanic passenger dataset.

    The model was trained using four features:

    - Passenger Class
    - Gender
    - Age
    - Ticket Fare

    The application demonstrates how Machine Learning
    models can be integrated into interactive web apps.
    """
)

st.caption(
    "Developed as part of the InternCircle "
    "Data Science & AI Internship."
)