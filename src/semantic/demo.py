"""
ProofPath AI - Semantic Engine Demonstration

Uses sample repository evidence to demonstrate
capability matching before GitHub integration.
"""

from src.semantic.capability_assessor import assess_capabilities


sample_evidence = [
    {
        "text": (
            "Implemented a KNN classification model using "
            "scikit-learn. Split the dataset into training "
            "and testing sets and evaluated model accuracy."
        ),
        "source_file": "notebooks/knn_demo.ipynb",
        "source_url": "https://github.com/example/project/blob/main/notebooks/knn_demo.ipynb",
        "evidence_type": "Machine learning implementation",
    },
    {
        "text": (
            "Used pandas to clean missing values, "
            "transform columns and perform exploratory "
            "data analysis."
        ),
        "source_file": "notebooks/data_analysis.ipynb",
        "source_url": "https://github.com/example/project/blob/main/notebooks/data_analysis.ipynb",
        "evidence_type": "Data analysis implementation",
    },
    {
        "text": (
            "Created reusable Python functions and classes "
            "to organise application logic and handle errors."
        ),
        "source_file": "src/main.py",
        "source_url": "https://github.com/example/project/blob/main/src/main.py",
        "evidence_type": "Python implementation",
    },
    {
        "text": (
            "Built a REST API using FastAPI and added "
            "automated tests using pytest."
        ),
        "source_file": "src/api.py",
        "source_url": "https://github.com/example/project/blob/main/src/api.py",
        "evidence_type": "Software engineering",
    },
]


if __name__ == "__main__":

    result = assess_capabilities(
        evidence_items=sample_evidence,
        claimed_skills=[
            "Machine Learning",
            "Data Analysis",
            "Python Programming",
            "Software Engineering",
            "AI Development",
        ],
    )

    print("\n" + "=" * 65)
    print("PROOFPATH AI - SEMANTIC CAPABILITY ASSESSMENT")
    print("=" * 65)

    for item in result["assessments"]:

        print(f"\nCapability: {item['capability']}")
        print(f"Status: {item['status']}")
        print(
            f"Best similarity: {item['best_similarity']:.4f}"
        )
        print(f"Explanation: {item['explanation']}")

        print("\nSupporting evidence:")

        for evidence in item["supporting_evidence"]:

            print(
                f"  Similarity: {evidence['similarity']}"
            )

            print(
                f"  Source: {evidence['source_file']}"
            )

            print(
                f"  Text: {evidence['text'][:160]}"
            )

    print("\n" + "=" * 65)
    print("SEMANTIC ASSESSMENT COMPLETED")
    print("=" * 65)