"""
check_data_quality.py

Scans data/ directory for CSV files and prints a table:

Rows   -> one CSV file
Cols   -> class labels
Values -> number of rows of that class

Usage:
    uv run scripts/check_data_quality.py
"""

from pathlib import Path
import pandas as pd

DATA_DIR = Path("data")


def main():
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"{DATA_DIR} not found")

    csv_files = sorted(DATA_DIR.glob("*.csv"))
    if not csv_files:
        print("No CSV files found.")
        return

    all_labels = set()
    per_file_counts = {}

    # First pass: collect all labels across all files
    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            print(f"[ERROR] Could not read {csv_path.name}: {e}")
            continue

        if "label" not in df.columns:
            print(f"[WARNING] {csv_path.name} has no 'label' column.")
            continue

        counts = df["label"].value_counts()
        per_file_counts[csv_path.name] = counts
        all_labels.update(counts.index.tolist())

    all_labels = sorted(all_labels)

    # Build table
    rows = []
    for fname in sorted(per_file_counts.keys()):
        counts = per_file_counts[fname]
        row = {"file": fname}
        for lab in all_labels:
            row[lab] = int(counts.get(lab, 0))
        rows.append(row)

    result_df = pd.DataFrame(rows)
    result_df = result_df.set_index("file")

    # Pretty print
    print("\n=== DATA QUALITY REPORT ===\n")
    print(result_df.fillna(0).astype(int).to_string())
    print("\nTotal files:", len(result_df))


if __name__ == "__main__":
    main()
