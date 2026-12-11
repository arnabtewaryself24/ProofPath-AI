
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "data" / "processed" / "ml_feature_dataset.csv"
OUTPUT_DIR = ROOT / "reports" / "ml"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 75)
print("PROOFPATH AI - CLASS AND COMMIT COVERAGE ANALYSIS")
print("=" * 75)

df = pd.read_csv(INPUT)

required = ["commit_sha", "technical_domain"]

missing = [column for column in required if column not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=required).copy()

df["commit_sha"] = df["commit_sha"].astype(str)
df["technical_domain"] = df["technical_domain"].astype(str)

# Count file-level records and independent commits per domain.
coverage = (
    df.groupby("technical_domain")
    .agg(
        file_records=("commit_sha", "size"),
        unique_commits=("commit_sha", "nunique")
    )
    .reset_index()
)

coverage["records_per_commit"] = (
    coverage["file_records"] /
    coverage["unique_commits"].clip(lower=1)
).round(2)

coverage["coverage_status"] = coverage["unique_commits"].apply(
    lambda count:
        "INSUFFICIENT" if count < 3
        else "LOW" if count < 5
        else "MODERATE" if count < 10
        else "BETTER"
)

coverage = coverage.sort_values(
    ["unique_commits", "file_records"],
    ascending=False
)

print("\n1. DOMAIN COVERAGE")
print("-" * 75)
print(coverage.to_string(index=False))

# Identify commits containing multiple technical domains.
domains_per_commit = (
    df.groupby("commit_sha")["technical_domain"]
    .nunique()
)

multi_domain_commits = domains_per_commit[
    domains_per_commit > 1
]

print("\n2. MULTI-DOMAIN COMMITS")
print("-" * 75)
print("Total unique commits:", df["commit_sha"].nunique())
print("Commits containing multiple domains:", len(multi_domain_commits))

# Identify domains that appear in only one commit.
rare_domains = coverage[
    coverage["unique_commits"] < 3
]

print("\n3. RARE DOMAINS")
print("-" * 75)

if rare_domains.empty:
    print("No domains below the three-commit threshold.")
else:
    print(rare_domains.to_string(index=False))

# Check whether attribution status changes the available coverage.
if "attribution_status" in df.columns:

    print("\n4. ATTRIBUTION BREAKDOWN")
    print("-" * 75)

    attribution = (
        df.groupby("attribution_status")
        .agg(
            file_records=("commit_sha", "size"),
            unique_commits=("commit_sha", "nunique")
        )
        .reset_index()
    )

    print(attribution.to_string(index=False))

# Create a detailed commit-domain mapping.
commit_domain_mapping = (
    df.groupby("technical_domain")["commit_sha"]
    .apply(lambda values: sorted(values.unique().tolist()))
    .to_dict()
)

report = {
    "total_file_records": int(len(df)),
    "total_unique_commits": int(df["commit_sha"].nunique()),
    "multi_domain_commits": int(len(multi_domain_commits)),
    "domain_coverage": coverage.to_dict(orient="records"),
    "rare_domains": rare_domains["technical_domain"].tolist(),
    "commit_domain_mapping": commit_domain_mapping,
    "interpretation": (
        "File records are not independent samples. "
        "Commit-level coverage is more informative for "
        "evaluating generalization."
    )
}

output_path = OUTPUT_DIR / "class_coverage_report.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4, ensure_ascii=False)

print("\n5. REPORT SAVED")
print("-" * 75)
print(output_path)

print("\n" + "=" * 75)
print("CLASS COVERAGE ANALYSIS COMPLETED")
print("=" * 75)
