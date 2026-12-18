"""
Stage 1: Dataset Understanding (read-only).

Loads IPD_LUNG 2.csv and inspects it. Nothing is modified, dropped or saved.

Run from the project root:
    .venv/bin/python src/stage1_dataset_understanding.py
"""

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "IPD_LUNG 2.csv"
ENCODING = "cp1252"  # the file is not valid UTF-8 (byte 0x96 = en-dash in cp1252)
TARGET = "label"


def section(title: str) -> None:
    """Print a header so each part of the output is easy to find."""
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main() -> None:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 50)

    # 1. Load
    df = pd.read_csv(DATA_PATH, encoding=ENCODING)

    # 2. Shape
    section("2. SHAPE (rows, columns)")
    print(df.shape)

    # 3. Column names and data types
    section("3. COLUMN NAMES AND DATA TYPES")
    df.info()

    # 4. First 10 records
    section("4. FIRST 10 RECORDS")
    print(df.head(10))

    # 5. Statistical summaries
    section("5a. SUMMARY OF NUMERIC COLUMNS")
    print(df.describe())
    section("5b. SUMMARY OF TEXT (object) COLUMNS")
    print(df.describe(include="object"))

    # 6. Numerical vs categorical (by pandas dtype)
    section("6. COLUMNS GROUPED BY PANDAS DTYPE")
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    object_cols = df.select_dtypes(include="object").columns.tolist()
    print("Numeric dtype:", numeric_cols)
    print("Object dtype: ", object_cols)
    print("\nDistinct non-missing values in each numeric column:")
    for col in numeric_cols:
        print(f"  {col:9s} -> {sorted(df[col].dropna().unique().tolist())}")

    # 7. Unique values
    section("7. UNIQUE VALUES PER COLUMN")
    print(df.nunique().to_string())
    for col in [TARGET, *numeric_cols]:
        print(f"\n--- {col} ---")
        print(df[col].value_counts(dropna=False).to_string())
    for col in ["Age/Sex", "SITE/LOCATION"]:
        print(f"\n--- {col}: 10 most common of {df[col].nunique()} ---")
        print(df[col].value_counts().head(10).to_string())
    bad_age_sex = df.loc[~df["Age/Sex"].str.match(r"^\d+/[MF]$"), "Age/Sex"]
    print("\nAge/Sex values NOT in the form '<number>/<M|F>':", bad_age_sex.tolist())

    # 8. Missing values
    section("8. MISSING VALUES")
    missing = df.isna().sum()
    print(pd.DataFrame({
        "missing": missing,
        "percent": (missing / len(df) * 100).round(2),
    }).to_string())

    # 9. Duplicate rows
    section("9. DUPLICATE ROWS")
    print("Exact duplicate rows:", df.duplicated().sum())
    print("Duplicates when slide_id is ignored:",
          df.drop(columns="slide_id").duplicated().sum())

    # 10. Repeated case IDs
    section("10. REPEATED CASE IDs")
    print(f"slide_id unique: {df['slide_id'].nunique()} of {len(df)}")
    print(f"case_id  unique: {df['case_id'].nunique()} of {len(df)}")
    repeated = df[df["case_id"].duplicated(keep=False)].sort_values("case_id")
    print(repeated[["slide_id", "case_id", TARGET, "Age/Sex", "SITE/LOCATION"]].to_string())
    print("Repeated cases with more than one label:",
          (repeated.groupby("case_id")[TARGET].nunique() > 1).sum())

    # 11. Target distribution
    section("11. TARGET DISTRIBUTION")
    counts = df[TARGET].value_counts()
    print(pd.DataFrame({
        "count": counts,
        "percent": (counts / len(df) * 100).round(2),
    }).to_string())

    # 14. Does any column reveal the target?
    section("14a. DOES THE DIAGNOSIS TEXT NAME THE TARGET?")
    diag = df["Diagnosis"].str.lower()
    says_adeno = diag.str.contains("adeno")
    says_squamous = diag.str.contains("squamous")
    mention = pd.Series("neither", index=df.index)
    mention[says_adeno & ~says_squamous] = "says 'adeno'"
    mention[says_squamous & ~says_adeno] = "says 'squamous'"
    mention[says_adeno & says_squamous] = "says both"
    print(pd.crosstab(mention, df[TARGET], margins=True))
    print("\nRows where the simple search found neither or both words:")
    unclear = df.loc[mention.isin(["neither", "says both"]), ["slide_id", TARGET, "Diagnosis"]]
    print(unclear.to_string(max_colwidth=110))

    section("14b. STRUCTURED IHC MARKERS vs TARGET (NaN shown as 'missing')")
    for col in numeric_cols:
        print(f"\n--- {col} ---")
        print(pd.crosstab(df[col].map({0.0: "0 (neg)", 1.0: "1 (pos)"}).fillna("missing"),
                          df[TARGET]))


if __name__ == "__main__":
    main()
