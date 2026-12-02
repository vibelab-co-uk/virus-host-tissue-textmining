
import argparse
import re
from pathlib import Path

import pandas as pd
import yaml


PUBMED_COLUMNS = [
    "pmid",
    "title",
    "abstract",
    "matched_terms",
    "literal_term_matched",
]

OUTPUT_COLUMNS = ["group_key", "virus_folder", *PUBMED_COLUMNS]


def read_yaml(config_path: str | Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def clean_filename(value, max_length: int = 150) -> str | None:
    if pd.isna(value):
        return None

    value = str(value).strip()

    if value in {"", "nan", "None", "<NA>"}:
        return None

    value = re.sub(r'[<>:"/\\|?*]', "_", value)
    value = re.sub(r"\s+", "_", value)
    value = value.strip("._")

    return value[:max_length] if value else None


def standardise_pubmed_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()

    rename_map = {
        "PMID": "pmid",
        "Pmid": "pmid",
        "Title": "title",
        "Abstract": "abstract",
        "Matched_terms": "matched_terms",
        "literal_matched_terms": "matched_terms",
    }

    df = df.rename(columns=rename_map)

    required = ["pmid", "title", "abstract"]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing PubMed result columns: {missing}")

    for col in PUBMED_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    df = df[ PUBMED_COLUMNS ].copy()
    df["pmid"] = df["pmid"].astype(str)

    return df


def build_folder_lookup(
    lookup: pd.DataFrame,
    group_key_col: str,
    folder_name_cols: list[str],
) -> dict:
    folder_to_group_key = {}

    for idx, row in lookup.iterrows():
        group_key = row[group_key_col]
        folder_to_group_key[f"virus_{idx}"] = group_key

        for col in folder_name_cols:
            if col not in lookup.columns:
                continue

            folder_name = clean_filename(row[col])

            if folder_name:
                folder_to_group_key[folder_name] = group_key

    return folder_to_group_key


def find_result_file(virus_dir: Path, result_file_prefix: str) -> Path | None:
    result_files = sorted(virus_dir.glob(f"{result_file_prefix}_*.csv"))
    return result_files[0] if result_files else None


def save_report(paths: list[str], output_file: Path, filename: str, column: str):
    if paths:
        pd.DataFrame({column: paths}).to_csv(
            output_file.with_name(filename),
            index=False,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Combine per-virus PubMed results into a single CSV."
    )
    parser.add_argument(
        "-c",
        "--config",
        default="config/pubmed_extraction.yml",
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()

    cfg = read_yaml(args.config)

    lookup_file = Path(cfg["input"]["file"])
    group_key_col = cfg["input"].get("group_key_column", "group_key")
    folder_name_cols = cfg.get("folder_naming", {}).get("priority_columns", [])

    combine_cfg = cfg["combine"]
    base_dir = Path(combine_cfg["base_dir"])
    result_file_prefix = combine_cfg.get("result_file_prefix", "pubmed_results")
    output_file = Path(combine_cfg["combined_file"])

    if not lookup_file.exists():
        raise FileNotFoundError(f"Cannot find lookup file: {lookup_file}")

    if not base_dir.exists():
        raise FileNotFoundError(f"Cannot find PubMed results directory: {base_dir}")

    lookup = pd.read_csv(lookup_file, encoding="utf-8-sig")
    lookup.columns = lookup.columns.str.strip()

    if group_key_col not in lookup.columns:
        raise ValueError(
            f"Column '{group_key_col}' not found in lookup file. "
            f"Available columns: {list(lookup.columns)}"
        )

    folder_to_group_key = build_folder_lookup(
        lookup,
        group_key_col,
        folder_name_cols,
    )

    all_rows = []
    missing_files = []
    empty_files = []
    skipped_folders = []

    virus_dirs = sorted(p for p in base_dir.iterdir() if p.is_dir())

    for virus_dir in virus_dirs:
        virus_folder = virus_dir.name
        group_key = folder_to_group_key.get(virus_folder)

        if group_key is None:
            skipped_folders.append(virus_folder)
            continue

        result_file = find_result_file(virus_dir, result_file_prefix)

        if result_file is None:
            missing_files.append(str(virus_dir))
            continue

        try:
            df = pd.read_csv(result_file, encoding="utf-8-sig")
        except pd.errors.EmptyDataError:
            empty_files.append(str(result_file))
            continue

        if df.empty:
            empty_files.append(str(result_file))
            continue

        try:
            df = standardise_pubmed_columns(df)
        except ValueError as e:
            print(f"Skipping {result_file}: {e}")
            continue

        df.insert(0, "group_key", group_key)
        df.insert(1, "virus_folder", virus_folder)
        all_rows.append(df)

    combined = (
        pd.concat(all_rows, ignore_index=True)
        if all_rows
        else pd.DataFrame(columns=OUTPUT_COLUMNS)
    )

    dedupe_subset = combine_cfg.get(
        "deduplicate_by",
        ["group_key", "virus_folder", "pmid"],
    )
    output_columns = combine_cfg.get("output_columns", OUTPUT_COLUMNS)

    combined = combined.drop_duplicates(subset=dedupe_subset)
    combined = combined[output_columns]

    output_file.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_file, index=False, encoding="utf-8-sig")

    save_report(
        skipped_folders,
        output_file,
        "skipped_unmatched_pubmed_folders.csv",
        "virus_folder",
    )
    save_report(
        missing_files,
        output_file,
        "missing_pubmed_result_files.csv",
        "path",
    )
    save_report(
        empty_files,
        output_file,
        "empty_pubmed_result_files.csv",
        "path",
    )

if __name__ == "__main__":
    main()
