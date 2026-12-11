
"""
ProofPath AI - Evidence-Grounded Explanation Engine

Transforms hybrid capability assessments into:
- Human-readable capability explanations
- Demonstrated technical strengths
- Evidence gaps
- Actionable learning recommendations
- Technical observations grounded in repository code

This version uses deterministic, evidence-grounded explanations.
An LLM explanation layer can be added later without changing
the evidence collection or assessment architecture.
"""

from collections import defaultdict


# ---------------------------------------------------------
# 1. CAPABILITY KNOWLEDGE
# ---------------------------------------------------------

CAPABILITY_GUIDANCE = {
    "Python Programming": {
        "description": (
            "Python programming involves writing reusable, "
            "structured code and using appropriate libraries."
        ),
        "recommendations": [
            "Practise writing reusable functions and classes.",
            "Organise projects into separate Python modules.",
            "Add exception handling and automated tests.",
        ],
    },

    "Data Analysis": {
        "description": (
            "Data analysis involves preparing, exploring, "
            "transforming and communicating insights from data."
        ),
        "recommendations": [
            "Practise handling missing values and duplicate records.",
            "Perform exploratory data analysis using Pandas.",
            "Create meaningful visualisations and explain findings.",
        ],
    },

    "Machine Learning": {
        "description": (
            "Machine learning involves preparing data, training "
            "models, generating predictions and evaluating results."
        ),
        "recommendations": [
            "Practise feature engineering and preprocessing.",
            "Compare multiple algorithms using the same dataset.",
            "Use cross-validation to evaluate model stability.",
            "Document model performance and limitations.",
        ],
    },

    "Software Engineering": {
        "description": (
            "Software engineering involves building maintainable, "
            "testable and well-structured applications."
        ),
        "recommendations": [
            "Organise code into reusable modules.",
            "Write automated tests for important functionality.",
            "Document setup instructions and project architecture.",
            "Use Git branches and meaningful commit messages.",
        ],
    },

    "AI Development": {
        "description": (
            "AI development involves integrating AI models, "
            "embeddings, semantic retrieval and intelligent workflows."
        ),
        "recommendations": [
            "Build a small application using an AI model API.",
            "Experiment with text embeddings and semantic search.",
            "Build a retrieval-based application with source citations.",
            "Evaluate AI outputs for accuracy and grounding.",
        ],
    },
}


# ---------------------------------------------------------
# 2. SIGNAL INTERPRETATION
# ---------------------------------------------------------

SIGNAL_EXPLANATIONS = {
    "knn": (
        "The repository contains a K-Nearest Neighbours "
        "classifier or related implementation."
    ),
    "train_test_split": (
        "The data is separated into training and testing sets "
        "before model evaluation."
    ),
    "model_training": (
        "The code contains a model-fitting operation."
    ),
    "prediction": (
        "The code contains a prediction operation."
    ),
    "evaluation": (
        "The code contains model evaluation metrics."
    ),
    "scaling": (
        "The code contains a feature-scaling implementation."
    ),
    "cross_validation": (
        "The code contains cross-validation or hyperparameter "
        "search functionality."
    ),
    "pandas": (
        "The repository uses Pandas for data manipulation."
    ),
    "numpy": (
        "The repository uses NumPy for numerical operations."
    ),
    "data_cleaning": (
        "The code contains data-cleaning operations."
    ),
    "eda": (
        "The code contains exploratory data analysis operations."
    ),
    "visualization": (
        "The repository contains data visualisation operations."
    ),
    "python_functions": (
        "The repository contains Python function definitions."
    ),
    "python_classes": (
        "The repository contains Python class definitions."
    ),
    "python_imports": (
        "The repository imports Python libraries."
    ),
    "python_tests": (
        "The repository contains automated testing indicators."
    ),
    "python_exceptions": (
        "The repository contains exception-handling indicators."
    ),
}


# ---------------------------------------------------------
# 3. EVIDENCE HELPERS
# ---------------------------------------------------------

def collect_signals(assessment):
    """Return unique detected signals for a capability."""

    signals = assessment.get("detected_signals", [])

    return {
        signal["signal_id"]: signal
        for signal in signals
        if signal.get("signal_id")
    }


def collect_source_files(assessment):
    """Identify files supporting the capability assessment."""

    files = set()

    for signal in assessment.get("detected_signals", []):
        for source in signal.get("sources", []):
            source_file = source.get("source_file")

            if source_file:
                files.add(source_file)

    for item in assessment.get("supporting_evidence", []):
        source_file = item.get("source_file")

        if source_file:
            files.add(source_file)

    return sorted(files)


def collect_source_links(assessment):
    """Collect unique GitHub source links."""

    links = set()

    for signal in assessment.get("detected_signals", []):
        for source in signal.get("sources", []):
            url = source.get("source_url")

            if url:
                links.add(url)

    for item in assessment.get("supporting_evidence", []):
        url = item.get("source_url")

        if url:
            links.add(url)

    return sorted(links)


def collect_evidence_locations(assessment):
    """Preserve notebook cell references and source locations."""

    locations = []

    for signal in assessment.get("detected_signals", []):
        for source in signal.get("sources", []):
            location = {
                "source_file": source.get("source_file"),
                "source_url": source.get("source_url"),
                "cell_index": source.get("cell_index"),
                "text": source.get("text", ""),
                "signal": signal.get("label"),
            }

            if location not in locations:
                locations.append(location)

    return locations


# ---------------------------------------------------------
# 4. TECHNICAL OBSERVATION ENGINE
# ---------------------------------------------------------

def inspect_technical_patterns(assessment):
    """
    Detect selected technical patterns in actual source evidence.

    These observations are preliminary static-code findings,
    not a substitute for executing or testing the project.
    """

    observations = []
    seen = set()

    for item in assessment.get("supporting_evidence", []):
        text = str(item.get("text", ""))
        normalized = text.lower()

        if (
            "fit_transform(x_test)" in normalized
            and "scaling_test_data_separately" not in seen
        ):
            observations.append({
                "type": "Potential preprocessing issue",
                "severity": "Review recommended",
                "finding": (
                    "The test data appears to be passed through "
                    "fit_transform(). This may fit a separate scaler "
                    "on the test set."
                ),
                "recommendation": (
                    "Fit the scaler on training data using "
                    "fit_transform(), then transform test data "
                    "using the same fitted scaler."
                ),
                "source_file": item.get("source_file"),
                "source_url": item.get("source_url"),
                "cell_index": item.get("cell_index"),
            })

            seen.add("scaling_test_data_separately")

    return observations


# ---------------------------------------------------------
# 5. CAPABILITY EXPLANATION
# ---------------------------------------------------------

def explain_capability(assessment):
    capability = assessment["capability"]

    status = assessment.get(
        "status",
        "Insufficient evidence",
    )

    signals = collect_signals(assessment)

    signal_ids = set(signals.keys())

    demonstrated_strengths = []

    for signal_id, signal in signals.items():
        explanation = SIGNAL_EXPLANATIONS.get(
            signal_id,
            f"Detected implementation signal: {signal['label']}.",
        )

        demonstrated_strengths.append({
            "signal": signal["label"],
            "explanation": explanation,
            "stronger_signal": signal.get("strong", False),
            "sources": signal.get("sources", []),
        })

    guidance = CAPABILITY_GUIDANCE.get(
        capability,
        {
            "description": (
                "This capability is assessed using available "
                "repository evidence."
            ),
            "recommendations": [],
        },
    )

    if status == "Evidence found":
        summary = (
            f"The repository contains implementation evidence "
            f"associated with {capability}. "
            f"{len(signals)} distinct configured signals were detected."
        )

    elif status == "Partial evidence":
        summary = (
            f"The repository contains some evidence associated "
            f"with {capability}, but additional implementation "
            "evidence would improve coverage."
        )

    else:
        summary = (
            f"The inspected repository did not provide sufficient "
            f"configured evidence for {capability}. "
            "This does not establish that the developer lacks "
            "this capability."
        )

    missing_recommendations = []

    if status != "Evidence found":
        missing_recommendations = guidance["recommendations"]

    technical_observations = inspect_technical_patterns(assessment)

    return {
        "capability": capability,
        "status": status,
        "summary": summary,
        "capability_description": guidance["description"],
        "detected_signal_count": len(signals),
        "demonstrated_strengths": demonstrated_strengths,
        "evidence_gaps": (
            missing_recommendations
            if status != "Evidence found"
            else []
        ),
        "learning_recommendations": guidance["recommendations"],
        "technical_observations": technical_observations,
        "source_files": collect_source_files(assessment),
        "source_links": collect_source_links(assessment),
        "evidence_locations": collect_evidence_locations(assessment),
        "best_similarity": assessment.get("best_similarity", 0.0),
        "limitations": [
            "Detected signals are indicators, not proof of proficiency.",
            "Static pattern inspection does not execute or test source code.",
            "Repository evidence does not independently establish authorship.",
            "Recommendations are based only on the inspected evidence.",
        ],
    }


# ---------------------------------------------------------
# 6. FULL REPOSITORY EXPLANATION
# ---------------------------------------------------------

def generate_explanations(assessment_report):
    """Generate grounded explanations for all assessed capabilities."""

    assessments = assessment_report.get("assessments", [])

    explanations = [
        explain_capability(assessment)
        for assessment in assessments
    ]

    return {
        "report_type": "PROOFPATH_EVIDENCE_EXPLANATION",
        "assessment_type": assessment_report.get(
            "assessment_type",
            "UNKNOWN",
        ),
        "explanation_method": "Evidence-grounded rule-based explanations",
        "capabilities_assessed": len(explanations),
        "capabilities": explanations,
        "repository_limitations": assessment_report.get(
            "limitations",
            [],
        ),
    }


# ---------------------------------------------------------
# 7. HUMAN-READABLE REPORT
# ---------------------------------------------------------

def print_explanation_report(explanation_report):

    print("\n")
    print("=" * 65)
    print("PROOFPATH AI - EVIDENCE EXPLANATION REPORT")
    print("=" * 65)

    for item in explanation_report["capabilities"]:

        print("\nCAPABILITY:", item["capability"])
        print("STATUS:", item["status"])

        print("\nExplanation:")
        print(item["summary"])

        print("\nDemonstrated strengths:")

        if item["demonstrated_strengths"]:
            for strength in item["demonstrated_strengths"]:
                print(
                    f"  + {strength['signal']}: "
                    f"{strength['explanation']}"
                )
        else:
            print("  No configured implementation signals detected.")

        print("\nEvidence files:")

        if item["source_files"]:
            for source_file in item["source_files"]:
                print("  -", source_file)
        else:
            print("  No source files identified.")

        print("\nLearning recommendations:")

        for recommendation in item["learning_recommendations"]:
            print("  -", recommendation)

        if item["technical_observations"]:
            print("\nTechnical observations:")

            for observation in item["technical_observations"]:
                print(
                    f"  ! {observation['type']}: "
                    f"{observation['finding']}"
                )

                print(
                    "    Recommendation:",
                    observation["recommendation"],
                )

                if observation.get("source_url"):
                    print(
                        "    Source:",
                        observation["source_url"],
                    )

    print("\n")
    print("=" * 65)
    print("EXPLANATION REPORT COMPLETED")
    print("=" * 65)
