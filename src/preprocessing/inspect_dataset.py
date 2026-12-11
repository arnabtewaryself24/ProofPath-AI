import pandas as pd
from pathlib import Path


# STEP 1: Locate the project directory

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# STEP 2: Locate the GitHub dataset

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "github_repositories.csv"
)


# STEP 3: Load the dataset

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    return df


# STEP 4: Inspect the dataset

def inspect_dataset(df):

    print("\n===================================")
    print("       PROOFPATH AI")
    print("       DATASET INSPECTION")
    print("===================================")

    print("\n1. DATASET DIMENSIONS")
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    print("\n2. DATASET COLUMNS")
    print(df.columns.tolist())

    print("\n3. DATA TYPES")
    print(df.dtypes)

    print("\n4. MISSING VALUES")
    print(df.isnull().sum())

    print("\n5. DUPLICATE RECORDS")
    print(df.duplicated(subset=["full_name"]).sum())

    print("\n6. PROGRAMMING LANGUAGE DISTRIBUTION")
    print(
        df["language"]
        .fillna("Not detected")
        .value_counts()
        .head(10)
    )

    print("\n7. TOP 5 REPOSITORIES BY STARS")

    top_repositories = df.nlargest(5, "stars")

    print(
        top_repositories[
            ["name", "language", "stars"]
        ].to_string(index=False)
    )

    print("\n8. NUMERICAL SUMMARY")

    print(df[["stars", "forks"]].describe())

    print("\n===================================")
    print("       INSPECTION COMPLETED")
    print("===================================")


# STEP 5: Main execution

if __name__ == "__main__":

    try:

        dataset = load_dataset()

        inspect_dataset(dataset)

    except Exception as error:

        print("\nError:", error)
