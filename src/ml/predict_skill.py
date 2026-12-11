
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "technical_domain_classifier.joblib"
)

CONFIDENCE_THRESHOLD = 0.60


class TechnicalDomainPredictor:
    """Load and use the ProofPath AI technical-domain model."""

    def __init__(self, model_path=MODEL_PATH):
        self.model_path = Path(model_path)
        self.model = None

        self.load_model()

    def load_model(self):
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found: {self.model_path}. "
                "Run python -m src.ml.train_classifier first."
            )

        self.model = joblib.load(self.model_path)

    def predict(self, commit_message):
        if self.model is None:
            raise RuntimeError("Model has not been loaded.")

        if not isinstance(commit_message, str):
            raise TypeError("Commit message must be a string.")

        commit_message = commit_message.strip()

        if not commit_message:
            raise ValueError("Commit message cannot be empty.")

        probabilities = self.model.predict_proba(
            [commit_message]
        )[0]

        classes = self.model.classes_

        ranked_indices = probabilities.argsort()[::-1]

        predicted_index = ranked_indices[0]
        predicted_domain = str(classes[predicted_index])
        confidence = float(probabilities[predicted_index])

        alternatives = [
            {
                "domain": str(classes[index]),
                "confidence": round(float(probabilities[index]), 4),
            }
            for index in ranked_indices[:3]
        ]

        if confidence < CONFIDENCE_THRESHOLD:
            review_status = "REVIEW_REQUIRED"
        else:
            review_status = "LOW_RISK_MODEL_PREDICTION"

        return {
            "predicted_domain": predicted_domain,
            "confidence": round(confidence, 4),
            "confidence_percentage": round(confidence * 100, 2),
            "review_status": review_status,
            "alternatives": alternatives,
            "model_name": "TF-IDF + Logistic Regression",
            "assessment_type": "Technical domain prediction",
            "limitations": [
                "Predictions are based on weakly labelled training data.",
                "Confidence is not a guarantee of correctness.",
                "This prediction does not establish developer proficiency.",
                "This prediction does not establish individual authorship.",
            ],
        }

    def predict_dataframe(self, dataframe, text_column="commit_message"):
        if text_column not in dataframe.columns:
            raise ValueError(
                f"Column '{text_column}' not found in dataframe."
            )

        results = []

        for message in dataframe[text_column].fillna("").astype(str):
            if not message.strip():
                results.append({
                    "predicted_domain": "Unknown",
                    "confidence": 0.0,
                    "confidence_percentage": 0.0,
                    "review_status": "REVIEW_REQUIRED",
                    "alternatives": [],
                })
            else:
                results.append(self.predict(message))

        predictions = pd.DataFrame(results, index=dataframe.index)

        return pd.concat(
            [
                dataframe.copy(),
                predictions.add_prefix("ml_"),
            ],
            axis=1,
        )


def predict_domain(commit_message):
    """Convenience function for other ProofPath AI modules."""

    predictor = TechnicalDomainPredictor()
    return predictor.predict(commit_message)


if __name__ == "__main__":

    predictor = TechnicalDomainPredictor()

    sample_message = (
        "Fix memory allocation and page table handling "
        "in the Linux kernel"
    )

    result = predictor.predict(sample_message)

    print("=" * 65)
    print("PROOFPATH AI - ML PREDICTION")
    print("=" * 65)

    print("\nInput:")
    print(sample_message)

    print("\nPredicted technical domain:")
    print(result["predicted_domain"])

    print("\nConfidence:")
    print(f'{result["confidence_percentage"]}%')

    print("\nReview status:")
    print(result["review_status"])

    print("\nTop alternative predictions:")

    for item in result["alternatives"]:
        print(
            f'{item["domain"]}: '
            f'{item["confidence"] * 100:.2f}%'
        )

    print("\nLimitations:")
    for limitation in result["limitations"]:
        print("-", limitation)
