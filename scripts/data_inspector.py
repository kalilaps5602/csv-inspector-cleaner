"""
data_inspector.py

Reads Data/sample_data.csv, prints a data quality report,
then exports a cleaned version to Data/cleaned_data.csv.

Usage:
    python scripts/data_inspector.py
"""

import re
import sys
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent.parent / "Data"
# The source file has a trailing space in its filename — read it as-is.
INPUT_CSV  = DATA_DIR / "sample_data.csv "
OUTPUT_CSV = DATA_DIR / "cleaned_data.csv"


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------

def load_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# 2. Quality report
# ---------------------------------------------------------------------------

def quality_report(df: pd.DataFrame) -> None:
    rows, cols = df.shape
    bar = "=" * 55

    print(f"\n{bar}")
    print("  DATA QUALITY REPORT")
    print(bar)
    print(f"\n  Rows: {rows}  |  Columns: {cols}")
    print(f"  Columns: {list(df.columns)}")

    # --- Missing values ---
    print(f"\n{'─' * 55}")
    print("  MISSING VALUES")
    print(f"{'─' * 55}")

    missing = df.isnull().sum()
    missing_cols = missing[missing > 0]

    if missing_cols.empty:
        print("  None found.")
    else:
        for col, count in missing_cols.items():
            pct = count / rows * 100
            print(f"  {col:<15} {count} missing  ({pct:.1f}%)")

    total_cells = rows * cols
    total_missing = df.isnull().sum().sum()
    print(f"\n  Total: {total_missing} missing cells out of {total_cells} ({total_missing / total_cells * 100:.1f}%)")

    # --- Duplicate rows ---
    print(f"\n{'─' * 55}")
    print("  DUPLICATE ROWS")
    print(f"{'─' * 55}")

    # duplicated() with keep=False marks every copy; keep='first' counts only the extras to remove
    dup_to_remove = df.duplicated(keep="first").sum()

    if dup_to_remove == 0:
        print("  None found.")
    else:
        print(f"  {dup_to_remove} duplicate row(s) will be removed (keeping first occurrence).")
        print("\n  All rows involved in a duplicate:")
        print(df[df.duplicated(keep=False)].to_string(index=True))

    # --- Email format ---
    print(f"\n{'─' * 55}")
    print("  EMAIL FORMAT")
    print(f"{'─' * 55}")

    if "email" not in df.columns:
        print("  No 'email' column found.")
    else:
        valid_re = re.compile(r'^[\w.%+\-]+@[\w.\-]+\.[a-zA-Z]{2,}$')

        # Rows with structurally invalid addresses
        invalid_mask = df["email"].notna() & ~df["email"].str.strip().apply(
            lambda x: bool(valid_re.match(x))
        )
        invalid_rows = df[invalid_mask]

        if invalid_rows.empty:
            print("  All addresses pass basic format validation.")
        else:
            print(f"  {len(invalid_rows)} invalid address(es):")
            for idx, row in invalid_rows.iterrows():
                print(f"    Row {idx}: {row['email']!r}")

        # Naming-convention breakdown (first-only vs first.last vs other)
        valid_emails = df["email"].dropna().str.strip().str.lower()
        conventions = {
            "first.last  (e.g. jane.smith@...)": valid_emails.str.match(r'^[a-z]+\.[a-z]+@'),
            "first-only  (e.g. john@...)":       valid_emails.str.match(r'^[a-z]+@'),
            "other":                              ~(valid_emails.str.match(r'^[a-z]+\.[a-z]+@') |
                                                    valid_emails.str.match(r'^[a-z]+@')),
        }
        print("\n  Naming conventions across all email addresses:")
        for label, mask in conventions.items():
            count = int(mask.sum())
            if count:
                print(f"    {label}: {count}")

    print(f"\n{bar}\n")


# ---------------------------------------------------------------------------
# 3. Clean
# ---------------------------------------------------------------------------

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()

    # Strip leading/trailing whitespace from every string column
    str_cols = cleaned.select_dtypes(include="object").columns
    cleaned[str_cols] = cleaned[str_cols].apply(lambda col: col.str.strip())

    # Remove duplicate rows, keeping the first occurrence
    before = len(cleaned)
    cleaned = cleaned.drop_duplicates(keep="first")
    removed = before - len(cleaned)
    print(f"  Removed {removed} duplicate row(s).")

    # Null values are retained — the quality report documents where they are.
    # Imputation strategy (mean, median, placeholder, etc.) is a business decision
    # best made after reviewing the report, not automated here.
    remaining_nulls = cleaned.isnull().sum()
    null_cols = remaining_nulls[remaining_nulls > 0]
    if not null_cols.empty:
        print(f"  Retained {null_cols.sum()} null(s) across columns: {list(null_cols.index)}")

    return cleaned


# ---------------------------------------------------------------------------
# 4. Export
# ---------------------------------------------------------------------------

def export(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)
    print(f"  Saved {len(df)} rows → {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not INPUT_CSV.exists():
        sys.exit(f"Error: input file not found at {INPUT_CSV}")

    print(f"  Loading: {INPUT_CSV}")
    df = load_data(INPUT_CSV)

    quality_report(df)

    print("CLEANING")
    print("─" * 55)
    df_clean = clean_data(df)

    print("\nEXPORTING")
    print("─" * 55)
    export(df_clean, OUTPUT_CSV)
    print("\nDone.")


if __name__ == "__main__":
    main()
