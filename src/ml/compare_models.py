
from pathlib import Path
import json
import warnings

import joblib
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


# ============================================================
# PROOFPATH AI - MODEL COMPARISON EXPERIMENT
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT / "data" / "processed" / "ml_feature_dataset.csv"
)

REPORT_DIR = ROOT / "reports" / "ml"
MODEL_DIR = ROOT / "models"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

COMPARISON_PATH = REPORT_DIR / "model_comparison.csv"
METRICS_PATH = REPORT_DIR / "model_comparison_metrics.json"
BEST_MODEL_PATH = (
    MODEL_DIR / "best_technical_domain_classifier_v2.joblib"
)


# ============================================================
# MODEL CONFIGURATION
# ============================================================

def build_models():

    models = {

        "Dummy Classifier": DummyClassifier(
            strategy="most_frequent"
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=42
        ),

        "Linear SVM": LinearSVC(
            class_weight="balanced",
            random_state=42
        ),

        "Multinomial Naive Bayes": MultinomialNB(
            alpha=0.5
        )

    }

    return models


def build_pipeline(classifier):

    return Pipeline([

        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 2),
                min_df=1,
                max_features=20000,
                sublinear_tf=True
            )
        ),

        ("classifier", classifier)

    ])


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 75)
    print("PROOFPATH AI - MODEL COMPARISON")
    print("=" * 75)

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Feature dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "commit_sha",
        "model_text_v2",
        "technical_domain"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # --------------------------------------------------------
    # 1. PREPARE DATA
    # --------------------------------------------------------

    df = df.dropna(
        subset=[
            "commit_sha",
            "model_text_v2",
            "technical_domain"
        ]
    ).copy()

    df["model_text_v2"] = (
        df["model_text_v2"].astype(str).str.strip()
    )

    df["technical_domain"] = (
        df["technical_domain"].astype(str).str.strip()
    )

    df = df[
        (df["model_text_v2"] != "")
        & (df["technical_domain"] != "")
    ].copy()

    X = df["model_text_v2"]
    y = df["technical_domain"]
    groups = df["commit_sha"]

    print("\nDATASET INFORMATION")
    print("-" * 75)

    print("Records:", len(df))
    print("Unique commits:", groups.nunique())
    print("Technical domains:", y.nunique())

    print("\nClass distribution:")

    print(y.value_counts().to_string())

    if groups.nunique() < 5:

        raise ValueError(
            "Not enough unique commits for grouped evaluation."
        )

    # --------------------------------------------------------
    # 2. GROUPED TRAIN / TEST SPLIT
    # --------------------------------------------------------

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=42
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]

    train_groups = set(groups.iloc[train_indices])
    test_groups = set(groups.iloc[test_indices])

    overlap = train_groups.intersection(test_groups)

    print("\nTRAIN / TEST SPLIT")
    print("-" * 75)

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Training commits:", len(train_groups))
    print("Testing commits:", len(test_groups))
    print("Commit group overlap:", len(overlap))

    if overlap:

        raise RuntimeError(
            "Data leakage detected: commit groups overlap."
        )

    unseen_test_labels = (
        set(y_test.unique()) - set(y_train.unique())
    )

    if unseen_test_labels:

        print("\nWARNING: Some test labels are absent from training:")

        for label in sorted(unseen_test_labels):
            print("-", label)

        print(
            "These classes cannot be learned by the fitted model."
        )

    # --------------------------------------------------------
    # 3. TRAIN AND EVALUATE MODELS
    # --------------------------------------------------------

    models = build_models()

    results = []
    trained_models = {}

    print("\nMODEL TRAINING AND EVALUATION")
    print("=" * 75)

    for model_name, classifier in models.items():

        print(f"\nTraining: {model_name}")
        print("-" * 75)

        pipeline = build_pipeline(classifier)

        try:

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            accuracy = accuracy_score(
                y_test,
                predictions
            )

            macro_f1 = f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            )

            weighted_f1 = f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            results.append({

                "model": model_name,
                "accuracy": float(accuracy),
                "macro_f1": float(macro_f1),
                "weighted_f1": float(weighted_f1)

            })

            trained_models[model_name] = pipeline

            print(f"Accuracy:    {accuracy:.4f}")
            print(f"Macro F1:    {macro_f1:.4f}")
            print(f"Weighted F1: {weighted_f1:.4f}")

        except Exception as error:

            warnings.warn(
                f"{model_name} failed: {error}"
            )

    if not results:

        raise RuntimeError(
            "No model completed training successfully."
        )

    # --------------------------------------------------------
    # 4. COMPARE MODELS
    # --------------------------------------------------------

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        by="macro_f1",
        ascending=False
    ).reset_index(drop=True)

    comparison.to_csv(
        COMPARISON_PATH,
        index=False
    )

    print("\nMODEL COMPARISON")
    print("=" * 75)

    print(
        comparison.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    # --------------------------------------------------------
    # 5. SELECT BEST EXPERIMENTAL MODEL
    # --------------------------------------------------------

    best_model_name = comparison.iloc[0]["model"]

    best_pipeline = trained_models[best_model_name]

    best_predictions = best_pipeline.predict(X_test)

    report = classification_report(
        y_test,
        best_predictions,
        output_dict=True,
        zero_division=0
    )

    print("\nBEST MODEL")
    print("=" * 75)

    print("Selected model:", best_model_name)

    print("\nClassification report:")

    print(
        classification_report(
            y_test,
            best_predictions,
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # 6. RETRAIN SELECTED MODEL ON FULL DATASET
    # --------------------------------------------------------

    final_classifier = build_models()[best_model_name]

    final_pipeline = build_pipeline(final_classifier)

    final_pipeline.fit(X, y)

    model_package = {

        "pipeline": final_pipeline,

        "model_name": best_model_name,

        "target": "technical_domain",

        "input_column": "model_text_v2",

        "training_records": int(len(df)),

        "unique_commits": int(groups.nunique()),

        "label_quality": "WEAK_HEURISTIC_LABEL",

        "limitations": [

            "Training labels are heuristic, not human verified.",

            "Dataset contains repeated file records per commit.",

            "Evaluation uses a commit-grouped holdout split.",

            "Small dataset and class imbalance limit reliability.",

            "Predictions do not establish developer proficiency.",

            "Predictions do not establish individual authorship."

        ]

    }

    joblib.dump(
        model_package,
        BEST_MODEL_PATH
    )

    # --------------------------------------------------------
    # 7. SAVE EXPERIMENT METRICS
    # --------------------------------------------------------

    metrics = {

        "experiment": "ProofPath AI Model Comparison",

        "selected_model": best_model_name,

        "dataset_records": int(len(df)),

        "unique_commits": int(groups.nunique()),

        "training_records": int(len(X_train)),

        "testing_records": int(len(X_test)),

        "training_commits": int(len(train_groups)),

        "testing_commits": int(len(test_groups)),

        "commit_group_overlap": int(len(overlap)),

        "unseen_test_labels": sorted(
            unseen_test_labels
        ),

        "models": results,

        "selected_model_classification_report": report,

        "evaluation_method": "GroupShuffleSplit by commit_sha",

        "label_quality": "WEAK_HEURISTIC_LABEL",

        "limitations": model_package["limitations"]

    }

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # 8. FINAL OUTPUT
    # --------------------------------------------------------

    print("\nSAVED OUTPUTS")
    print("=" * 75)

    print("Comparison:", COMPARISON_PATH)
    print("Metrics:", METRICS_PATH)
    print("Experimental model:", BEST_MODEL_PATH)

    print("\nIMPORTANT")

    print(
        "The selected model is an experimental technical-domain classifier."
    )

    print(
        "Its evaluation scores are not proof of real-world proficiency."
    )

    print(
        "The final model was refitted on the complete available dataset."
    )

    print("\n" + "=" * 75)
    print("MODEL COMPARISON COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
