
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


# Resolve project root and register it before importing src.
ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ml.predict_skill import TechnicalDomainPredictor


MODEL_PATH = ROOT / "models" / "technical_domain_classifier.joblib"
DATA_PATH = ROOT / "data" / "processed" / "ml_training_dataset.csv"


st.set_page_config(
    page_title="ProofPath AI | ML Analysis",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 ProofPath AI — ML Analysis")
st.caption("Technical domain classification using machine learning")

st.info(
    "Experimental model: predictions are based on weakly labelled "
    "training data. They do not establish developer proficiency "
    "or individual authorship."
)

if not MODEL_PATH.exists():
    st.error("Trained model not found. Train the model first.")
    st.stop()

@st.cache_resource
def load_predictor():
    return TechnicalDomainPredictor()

try:
    predictor = load_predictor()
except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()

st.success("ML model loaded successfully")

tab1, tab2, tab3 = st.tabs(
    ["Single Prediction", "Batch Analysis", "Model Information"]
)

with tab1:
    st.subheader("Analyse a commit")

    message = st.text_area(
        "Enter GitHub commit message",
        placeholder="Example: Fix memory allocation in kernel...",
        height=150,
    )

    if st.button("Predict Technical Domain", type="primary"):
        if not message.strip():
            st.warning("Enter a commit message first.")
        else:
            try:
                result = predictor.predict(message)

                st.subheader("Prediction")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Predicted Domain",
                        result["predicted_domain"],
                    )

                with col2:
                    st.metric(
                        "Model Confidence",
                        f'{result["confidence_percentage"]}%',
                    )

                if result["review_status"] == "REVIEW_REQUIRED":
                    st.warning(
                        "Low-confidence prediction. "
                        "Human verification is required."
                    )
                else:
                    st.info(
                        "Model prediction generated. "
                        "It is not independently verified."
                    )

                st.subheader("Alternative predictions")

                alternatives = pd.DataFrame(
                    result["alternatives"]
                )

                alternatives["confidence"] = (
                    alternatives["confidence"] * 100
                )

                st.bar_chart(
                    alternatives.set_index("domain")["confidence"]
                )

                st.dataframe(
                    alternatives,
                    use_container_width=True,
                )

            except Exception as error:
                st.error(f"Prediction failed: {error}")

with tab2:
    st.subheader("Batch commit analysis")

    uploaded_file = st.file_uploader(
        "Upload a CSV containing a commit_message column",
        type=["csv"],
    )

    if uploaded_file is not None:
        try:
            dataframe = pd.read_csv(uploaded_file)

            if "commit_message" not in dataframe.columns:
                st.error(
                    "CSV must contain a commit_message column."
                )
            else:
                st.write("Input records:", len(dataframe))

                if st.button("Run Batch Predictions"):
                    results = predictor.predict_dataframe(dataframe)

                    st.session_state["ml_batch_results"] = results

                if "ml_batch_results" in st.session_state:
                    results = st.session_state["ml_batch_results"]

                    st.subheader("Prediction results")

                    st.dataframe(
                        results,
                        use_container_width=True,
                    )

                    review_count = (
                        results["ml_review_status"]
                        == "REVIEW_REQUIRED"
                    ).sum()

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Total predictions",
                        len(results),
                    )

                    col2.metric(
                        "Require review",
                        int(review_count),
                    )

                    csv = results.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        "Download Prediction Results",
                        data=csv,
                        file_name="proofpath_ml_predictions.csv",
                        mime="text/csv",
                    )

        except Exception as error:
            st.error(f"Batch analysis failed: {error}")

with tab3:
    st.subheader("Model Information")

    st.write("**Algorithm:** TF-IDF + Logistic Regression")
    st.write("**Input:** GitHub commit message")
    st.write("**Output:** Predicted technical domain")
    st.write("**Confidence threshold:** 60% (initial review rule)")

    st.write("**Training dataset:**")

    if DATA_PATH.exists():
        training_data = pd.read_csv(DATA_PATH)

        col1, col2 = st.columns(2)

        col1.metric("Training records available", len(training_data))
        col2.metric(
            "Technical domains",
            training_data["technical_domain"].nunique(),
        )

        st.write("Training label distribution")

        st.bar_chart(
            training_data["technical_domain"].value_counts()
        )

    st.warning(
        "The current model is experimental. Its evaluation "
        "metrics are not evidence of reliable real-world performance."
    )

st.divider()

st.caption(
    "ProofPath AI | Evidence-based GitHub technical assessment"
)
