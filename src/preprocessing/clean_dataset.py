import pandas as pd
from pathlib import Path


# STEP 1: Define project paths

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_PATH = (
    PROJECT_ROOT / "data" / "raw"
    / "github_repositories.csv"
)

PROCESSED_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "github_repositories_cleaned.csv"
)


# STEP 2: Load raw dataset

def load_data():

    print("\nLoading raw dataset...")

    df = pd.read_csv(RAW_PATH)

    print("Original shape:", df.shape)

    return df


# STEP 3: Clean dataset

def clean_data(df):

    print("\nStarting data cleaning...")

    df = df.copy()

    # Remove duplicate repositories

    df = df.drop_duplicates(
        subset=["full_name"]
    )

    # Handle missing programming languages

    df["language"] = (
        df["language"].fillna("Unknown")
    )

    # Handle missing descriptions

    df["description"] = (
        df["description"].fillna("No description available")
    )

    # Convert numeric columns

    df["stars"] = pd.to_numeric(
        df["stars"], errors="coerce"
    ).fillna(0)

    df["forks"] = pd.to_numeric(
        df["forks"], errors="coerce"
    ).fillna(0)

    # Convert boolean columns

    for column in ["is_fork", "is_archived"]:

        df[column] = (
            df[column]
            .astype("boolean")
            .fillna(False)
            .astype(bool)
        )

    # Convert date columns

    date_columns = [
        "created_at",
        "updated_at"
    ]

    for column in date_columns:

        df[column] = pd.to_datetime(
            df[column],
            errors="coerce",
            utc=True
        )

    # Remove invalid repository names

    df = df.dropna(subset=["full_name"])

    print("Cleaning completed!")

    return df


# STEP 4: Feature engineering

def create_features(df):

    print("\nCreating additional features...")

    df = df.copy()

    current_time = pd.Timestamp.now(tz="UTC")

    # Repository age in days

    df["repository_age_days"] = (
        current_time - df["created_at"]
    ).dt.days

    # Days since last update

    df["days_since_update"] = (
        current_time - df["updated_at"]
    ).dt.days

    # Log transformation for highly skewed popularity data

    import numpy as np

    df["log_stars"] = np.log1p(df["stars"])

    df["log_forks"] = np.log1p(df["forks"])

    return df


# STEP 5: Save processed dataset

def save_data(df):

    PROCESSED_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        PROCESSED_PATH,
        index=False
    )

    print("\nProcessed dataset saved!")
    print("Location:", PROCESSED_PATH)


# STEP 6: Main execution

if __name__ == "__main__":

    try:

        df = load_data()

        df = clean_data(df)

        df = create_features(df)

        save_data(df)

        print("\nFinal dataset shape:", df.shape)

        print("\nMissing values:")
        print(df.isnull().sum())

        print("\nPROOFPATH AI PREPROCESSING COMPLETED")

    except Exception as error:

        print("\nError:", error)
