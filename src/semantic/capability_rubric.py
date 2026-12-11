
"""
ProofPath AI - Capability Rubric

Defines capability descriptions and observable implementation signals.
Signals are evidence indicators, not proof of proficiency.
"""

CAPABILITY_RUBRIC = {
    "Python Programming": {
        "description": (
            "Ability to develop software using Python, including "
            "functions, classes, modular programming, exception handling, "
            "file handling and reusable code."
        ),
        "signals": [
            "Python imports and library usage",
            "Python function definitions",
            "Python classes and object-oriented programming",
            "Data structures and iteration",
            "File processing and data handling",
            "Exception handling",
        ],
        "stronger_signals": [
            "Reusable modular implementation",
            "Automated Python tests",
            "Documented and reproducible implementation",
        ],
        "patterns": [
            {
                "id": "python_imports",
                "label": "Python library imports",
                "terms": [
                    "import numpy",
                    "import pandas",
                    "import sklearn",
                    "from sklearn",
                    "import matplotlib",
                    "import seaborn",
                ],
                "strong": False,
            },
            {
                "id": "python_functions",
                "label": "Function definitions",
                "terms": ["def "],
                "strong": False,
            },
            {
                "id": "python_classes",
                "label": "Class definitions",
                "terms": ["class "],
                "strong": False,
            },
            {
                "id": "python_exceptions",
                "label": "Exception handling",
                "terms": ["try:", "except ", "finally:"],
                "strong": False,
            },
            {
                "id": "python_tests",
                "label": "Automated tests",
                "terms": ["pytest", "unittest", "assert "],
                "strong": True,
            },
        ],
    },

    "Data Analysis": {
        "description": (
            "Ability to analyse data using cleaning, transformation, "
            "exploratory analysis, pandas, NumPy, statistics and "
            "visualisation."
        ),
        "signals": [
            "Pandas data manipulation",
            "NumPy numerical analysis",
            "Data cleaning and preprocessing",
            "Exploratory data analysis",
            "Statistical analysis",
            "Data visualisation",
        ],
        "stronger_signals": [
            "Reproducible analysis pipeline",
            "Meaningful analytical visualisations",
            "Documented analytical methodology",
        ],
        "patterns": [
            {
                "id": "pandas",
                "label": "Pandas data manipulation",
                "terms": ["pd.read_csv", "pd.dataframe", "read_excel"],
                "strong": False,
            },
            {
                "id": "numpy",
                "label": "NumPy numerical operations",
                "terms": ["np.array", "np.mean", "np.std", "numpy."],
                "strong": False,
            },
            {
                "id": "data_cleaning",
                "label": "Data cleaning",
                "terms": [
                    "dropna",
                    "fillna",
                    "isnull",
                    "drop_duplicates",
                    "replace(",
                ],
                "strong": False,
            },
            {
                "id": "eda",
                "label": "Exploratory data analysis",
                "terms": [
                    "describe()",
                    "value_counts()",
                    "groupby(",
                    "corr()",
                ],
                "strong": False,
            },
            {
                "id": "visualization",
                "label": "Data visualisation",
                "terms": [
                    "plt.plot",
                    "plt.hist",
                    "plt.scatter",
                    "sns.",
                ],
                "strong": True,
            },
        ],
    },

    "Machine Learning": {
        "description": (
            "Ability to develop machine learning solutions using "
            "classification, regression, clustering, feature engineering, "
            "model training, train-test splitting and model evaluation."
        ),
        "signals": [
            "Machine learning library usage",
            "Classification and regression",
            "Model training",
            "Train-test split",
            "Prediction",
            "Model evaluation",
        ],
        "stronger_signals": [
            "Cross-validation",
            "Model comparison against a baseline",
            "Evaluation using appropriate metrics",
            "Reproducible machine learning pipeline",
        ],
        "patterns": [
            {
                "id": "ml_imports",
                "label": "Machine learning library usage",
                "terms": [
                    "from sklearn",
                    "import sklearn",
                    "sklearn.",
                ],
                "strong": False,
            },
            {
                "id": "knn",
                "label": "K-Nearest Neighbours implementation",
                "terms": [
                    "kneighborsclassifier",
                    "kneighborsregressor",
                    "kneighbors",
                ],
                "strong": False,
            },
            {
                "id": "classification",
                "label": "Classification model implementation",
                "terms": [
                    "decisiontreeclassifier",
                    "randomforestclassifier",
                    "logisticregression",
                    "svc(",
                ],
                "strong": False,
            },
            {
                "id": "train_test_split",
                "label": "Training and testing data separation",
                "terms": ["train_test_split"],
                "strong": False,
            },
            {
                "id": "model_training",
                "label": "Model training",
                "terms": [".fit("],
                "strong": False,
            },
            {
                "id": "prediction",
                "label": "Model prediction",
                "terms": [".predict("],
                "strong": False,
            },
            {
                "id": "evaluation",
                "label": "Model evaluation metrics",
                "terms": [
                    "accuracy_score",
                    "confusion_matrix",
                    "classification_report",
                    "mean_squared_error",
                    "precision_score",
                    "recall_score",
                    "f1_score",
                ],
                "strong": True,
            },
            {
                "id": "cross_validation",
                "label": "Cross-validation",
                "terms": [
                    "cross_val_score",
                    "cross_validate",
                    "gridsearchcv",
                    "randomizedsearchcv",
                ],
                "strong": True,
            },
            {
                "id": "scaling",
                "label": "Feature scaling",
                "terms": [
                    "standardscaler",
                    "minmaxscaler",
                    "robustscaler",
                ],
                "strong": False,
            },
        ],
    },

    "Software Engineering": {
        "description": (
            "Ability to build maintainable software through project "
            "architecture, modular design, version control, APIs, "
            "automated testing and documentation."
        ),
        "signals": [
            "Modular project architecture",
            "Git version control",
            "API development and integration",
            "Software testing",
            "Code documentation",
            "Application configuration",
        ],
        "stronger_signals": [
            "Automated test suites",
            "Continuous integration",
            "Deployment configuration",
            "Maintainable application architecture",
        ],
        "patterns": [
            {
                "id": "api",
                "label": "API integration",
                "terms": [
                    "requests.get",
                    "requests.post",
                    "fastapi",
                    "flask",
                ],
                "strong": False,
            },
            {
                "id": "testing",
                "label": "Software testing",
                "terms": ["pytest", "unittest"],
                "strong": True,
            },
            {
                "id": "modularity",
                "label": "Modular implementation",
                "terms": ["__init__.py", "from src.", "import src."],
                "strong": False,
            },
            {
                "id": "documentation",
                "label": "Code documentation",
                "terms": ["readme", "docstring"],
                "strong": False,
            },
        ],
    },

    "AI Development": {
        "description": (
            "Ability to develop AI-powered applications using LLMs, "
            "prompt engineering, embeddings, semantic search, RAG "
            "and AI APIs."
        ),
        "signals": [
            "Large language model integration",
            "Prompt engineering",
            "Text embeddings",
            "Semantic search",
            "Retrieval augmented generation",
            "AI API integration",
        ],
        "stronger_signals": [
            "Grounded retrieval with source citations",
            "Evaluation of AI-generated responses",
            "Deployed AI application",
        ],
        "patterns": [
            {
                "id": "llm",
                "label": "Language model integration",
                "terms": [
                    "openai",
                    "anthropic",
                    "generativeai",
                    "chatcompletion",
                ],
                "strong": False,
            },
            {
                "id": "embeddings",
                "label": "Text embeddings",
                "terms": [
                    "sentence_transformer",
                    "sentence-transformers",
                    "embedding",
                ],
                "strong": False,
            },
            {
                "id": "rag",
                "label": "Retrieval augmented generation",
                "terms": ["retrieval", "vectorstore", "faiss"],
                "strong": False,
            },
            {
                "id": "semantic_search",
                "label": "Semantic search",
                "terms": ["cosine_similarity", "semantic_search"],
                "strong": False,
            },
        ],
    },
}
