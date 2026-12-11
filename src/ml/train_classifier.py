
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml_training_dataset.csv"
)

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports" / "ml"

MODEL_PATH = MODEL_DIR / "technical_domain_classifier.joblib"
METRICS_PATH = REPORT_DIR / "training_metrics.json"
PREDICTIONS_PATH = REPORT_DIR / "test_predictions.csv"
CONFUSION_PATH = REPORT_DIR / "confusion_matrix.csv"


# --------------------------------------------------
# 2. LOAD AND VALIDATE DATA
# --------------------------------------------------

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {DATA_PATH}\n"
            "Run: python -m src.ml.prepare_dataset"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "commit_sha",
        "commit_message",
        "technical_domain",
        "label_type",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Remove rows without usable text or labels.
    df = df.dropna(
        subset=[
            "commit_sha",
            "commit_message",
            "technical_domain",
        ]
    ).copy()

    df["commit_message"] = (
        df["commit_message"].astype(str).str.strip()
    )

    df["technical_domain"] = (
        df["technical_domain"].astype(str).str.strip()
    )

    df = df[
        (df["commit_message"] != "")
        & (df["technical_domain"] != "")
    ].copy()

    if df.empty:
        raise ValueError("No usable training records found.")

    return df


# --------------------------------------------------
# 3. BUILD THE ML PIPELINE
# --------------------------------------------------

def build_model():

    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    max_features=5000,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    return pipeline


# --------------------------------------------------
# 4. TRAIN AND EVALUATE
# --------------------------------------------------

def train_classifier():

    print("=" * 70)
    print("PROOFPATH AI - TECHNICAL DOMAIN CLASSIFIER")
    print("=" * 70)

    df = load_dataset()

    X = df["commit_message"]
    y = df["technical_domain"]
    groups = df["commit_sha"]

    unique_commits = groups.nunique()
    unique_classes = y.nunique()

    print("\nDATASET INFORMATION")
    print("-" * 70)
    print("Total records:", len(df))
    print("Unique commits:", unique_commits)
    print("Technical domains:", unique_classes)

    print("\nClass distribution:")
    print(y.value_counts().to_string())

    # Require enough independent commits for a basic
    # group-based holdout evaluation.
    if unique_commits < 5:
        raise ValueError(
            "Insufficient independent commits for evaluation. "
            "Collect more commit evidence before training."
        )

    if unique_classes < 2:
        raise ValueError(
            "At least two technical-domain classes are required."
        )

    # Keep all files from one commit in the same split.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=42,
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]

    train_groups = groups.iloc[train_indices]
    test_groups = groups.iloc[test_indices]

    print("\nTRAIN / TEST SPLIT")
    print("-" * 70)
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Training commits:", train_groups.nunique())
    print("Testing commits:", test_groups.nunique())

    # Explicit leakage check.
    overlap = set(train_groups) & set(test_groups)

    if overlap:
        raise RuntimeError(
            "Data leakage detected: commit groups overlap."
        )

    print("Commit group overlap: 0")

    if y_train.nunique() < 2:
        raise ValueError(
            "Training split contains fewer than two classes. "
            "More diverse labelled commit evidence is required."
        )

    # Build and train.
    model = build_model()

    print("\nTRAINING MODEL")
    print("-" * 70)

    model.fit(X_train, y_train)

    print("Model training completed.")

    # Predictions.
    predictions = model.predict(X_test)

    # Metrics.
    accuracy = accuracy_score(y_test, predictions)

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0,
    )

    labels = sorted(set(y_train) | set(y_test))

    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    )

    print("\nMODEL EVALUATION")
    print("-" * 70)
    print(f"Accuracy:   {accuracy:.4f}")
    print(f"Macro F1:   {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=labels,
            zero_division=0,
        )
    )

    # Save predictions.
    prediction_df = df.iloc[test_indices].copy()

    prediction_df["predicted_domain"] = predictions
    prediction_df["prediction_correct"] = (
        prediction_df["technical_domain"]
        == prediction_df["predicted_domain"]
    )

    # Save prediction confidence.
    probabilities = model.predict_proba(X_test)

    prediction_df["prediction_confidence"] = (
        probabilities.max(axis=1)
    )

    prediction_df["prediction_status"] = (
        prediction_df["prediction_confidence"]
        .apply(
            lambda value:
            "REVIEW_REQUIRED"
            if value < 0.60
            else "MODEL_PREDICTION"
        )
    )

    # Save artifacts.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    prediction_df.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    confusion_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels,
    )

    confusion_df.to_csv(CONFUSION_PATH)

    metrics = {
        "model_name": "TF-IDF + Logistic Regression",
        "task": "Technical domain classification",
        "input_feature": "Commit message",
        "target": "Heuristic technical-domain label",
        "label_type": "WEAK_HEURISTIC_LABEL",
        "total_records": int(len(df)),
        "unique_commits": int(unique_commits),
        "training_records": int(len(X_train)),
        "testing_records": int(len(X_test)),
        "training_commits": int(train_groups.nunique()),
        "testing_commits": int(test_groups.nunique()),
        "commit_group_overlap": int(len(overlap)),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "classes": labels,
        "classification_report": report,
        "limitations": [
            "Training labels are heuristic and not human-verified.",
            "Commit messages may not accurately describe every changed file.",
            "The dataset is small and class-imbalanced.",
            "Evaluation does not establish developer proficiency.",
            "The model does not establish individual authorship.",
        ],
    }

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            indent=4,
        )

    # Final summary.
    print("\nSAVED OUTPUTS")
    print("-" * 70)
    print("Trained model:", MODEL_PATH)
    print("Metrics:", METRICS_PATH)
    print("Predictions:", PREDICTIONS_PATH)
    print("Confusion matrix:", CONFUSION_PATH)

    print("\nIMPORTANT LIMITATIONS")
    print("- Labels are heuristic, not verified ground truth.")
    print("- Results are experimental.")
    print("- This model does not assess developer proficiency.")

    print("\nTRAINING PIPELINE COMPLETED")


if __name__ == "__main__":
    train_classifier()

