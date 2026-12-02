from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

MODEL_FILES = {
    "raw": "relation_predictions_raw.csv",
    "valid": "relation_predictions_valid.csv",
    "review": "relation_predictions_review.csv",
    "invalid": "relation_predictions_invalid.csv",
}

RELATION_ORDER = ["positive", "negative", "uncertain", "not_asserted"]
STATUS_ORDER = ["valid", "review", "invalid"]


def clean_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def read_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype={"pmid": str}, low_memory=False)


def discover_models(output_root: Path) -> Dict[str, Path]:
    models: Dict[str, Path] = {}
    for child in sorted(output_root.iterdir()):
        if not child.is_dir():
            continue
        if (child / MODEL_FILES["raw"]).exists():
            models[child.name] = child
    return models


def load_model_outputs(model_name: str, model_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    raw = read_csv_if_exists(model_dir / MODEL_FILES["raw"])
    if raw.empty:
        return raw, pd.DataFrame()

    raw["candidate_id"] = raw["candidate_id"].astype(str)
    raw["model_name"] = model_name

    validated_parts: List[pd.DataFrame] = []
    for status in STATUS_ORDER:
        frame = read_csv_if_exists(model_dir / MODEL_FILES[status])
        if frame.empty:
            continue
        frame["candidate_id"] = frame["candidate_id"].astype(str)
        frame["validation_status"] = status
        frame["model_name"] = model_name
        validated_parts.append(frame)

    if validated_parts:
        validated = pd.concat(validated_parts, ignore_index=True, sort=False)
    else:
        validated = raw.copy()
        if "validation_status" not in validated.columns:
            validated["validation_status"] = np.where(
                validated.get("parse_success", False).astype(str).str.lower().isin(["true", "1"]),
                "unvalidated",
                "invalid",
            )

    return raw, validated


def safe_bool_rate(series: pd.Series) -> float:
    if series.empty:
        return np.nan
    values = series.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])
    return float(values.mean())


def numeric_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def model_summary(model_name: str, raw: pd.DataFrame, validated: pd.DataFrame) -> Dict:
    total = len(raw)
    valid_n = int((validated.get("validation_status", pd.Series(dtype=str)) == "valid").sum())
    review_n = int((validated.get("validation_status", pd.Series(dtype=str)) == "review").sum())
    invalid_n = int((validated.get("validation_status", pd.Series(dtype=str)) == "invalid").sum())

    usable = validated[
        validated.get("validation_status", pd.Series(index=validated.index, dtype=str)).isin(["valid", "review"])
    ].copy()

    conf = numeric_series(usable, "validated_confidence")
    if conf.empty or conf.notna().sum() == 0:
        conf = numeric_series(usable, "llm_confidence")

    quote_issue_rate = np.nan
    if "validation_issues" in validated.columns and len(validated):
        quote_issue_rate = validated["validation_issues"].fillna("").str.contains(
            "evidence_quote_not_in_context|missing_required_evidence_quote", regex=True
        ).mean()

    return {
        "model": model_name,
        "n_raw": total,
        "n_unique_candidates": raw["candidate_id"].nunique() if "candidate_id" in raw.columns else np.nan,
        "parse_success_rate": safe_bool_rate(raw["parse_success"]) if "parse_success" in raw.columns else np.nan,
        "n_valid": valid_n,
        "n_review": review_n,
        "n_invalid": invalid_n,
        "valid_rate": valid_n / total if total else np.nan,
        "review_rate": review_n / total if total else np.nan,
        "invalid_rate": invalid_n / total if total else np.nan,
        "usable_rate": (valid_n + review_n) / total if total else np.nan,
        "mean_confidence": conf.mean() if conf.notna().any() else np.nan,
        "median_confidence": conf.median() if conf.notna().any() else np.nan,
        "model_requested_review_rate": (
            safe_bool_rate(usable["llm_requires_manual_review"])
            if "llm_requires_manual_review" in usable.columns
            else np.nan
        ),
        "quote_validation_issue_rate": quote_issue_rate,
    }


def make_label_distribution(all_validated: pd.DataFrame) -> pd.DataFrame:
    usable = all_validated[
        all_validated["validation_status"].isin(["valid", "review"])
    ].copy()
    usable["relation_status"] = usable["relation_status"].map(clean_text)

    counts = (
        usable.groupby(["model_name", "relation_status"], dropna=False)
        .size()
        .reset_index(name="n")
    )
    totals = counts.groupby("model_name")["n"].transform("sum")
    counts["proportion"] = counts["n"] / totals
    return counts.sort_values(["model_name", "relation_status"])


def make_category_distribution(
    all_validated: pd.DataFrame,
    column: str,
) -> pd.DataFrame:
    usable = all_validated[
        all_validated["validation_status"].isin(["valid", "review"])
    ].copy()
    if column not in usable.columns:
        return pd.DataFrame()

    usable[column] = usable[column].map(clean_text)
    out = (
        usable.groupby(["model_name", column], dropna=False)
        .size()
        .reset_index(name="n")
    )
    out["proportion"] = out["n"] / out.groupby("model_name")["n"].transform("sum")
    return out.sort_values(["model_name", column])


def make_issue_counts(all_validated: pd.DataFrame, column: str) -> pd.DataFrame:
    if column not in all_validated.columns:
        return pd.DataFrame(columns=["model_name", column, "n"])

    rows = []
    for _, row in all_validated[["model_name", column]].iterrows():
        text = clean_text(row[column])
        if not text:
            continue
        for issue in [x.strip() for x in text.split(";") if x.strip()]:
            rows.append({"model_name": row["model_name"], column: issue})

    if not rows:
        return pd.DataFrame(columns=["model_name", column, "n"])

    return (
        pd.DataFrame(rows)
        .groupby(["model_name", column])
        .size()
        .reset_index(name="n")
        .sort_values(["model_name", "n"], ascending=[True, False])
    )


def prediction_matrix(all_validated: pd.DataFrame) -> pd.DataFrame:
    usable = all_validated[
        all_validated["validation_status"].isin(["valid", "review"])
    ].copy()
    usable = usable.drop_duplicates(["candidate_id", "model_name"], keep="first")
    matrix = usable.pivot(
        index="candidate_id",
        columns="model_name",
        values="relation_status",
    )
    return matrix


def pairwise_agreement(matrix: pd.DataFrame) -> pd.DataFrame:
    models = list(matrix.columns)
    rows = []
    for i, m1 in enumerate(models):
        for m2 in models[i + 1:]:
            pair = matrix[[m1, m2]].dropna()
            if pair.empty:
                continue
            observed = (pair[m1] == pair[m2]).mean()
            kappa = cohen_kappa_score(pair[m1], pair[m2])
            rows.append({
                "model_1": m1,
                "model_2": m2,
                "n_compared": len(pair),
                "observed_agreement": observed,
                "cohen_kappa": kappa,
            })
    return pd.DataFrame(rows)


def candidate_agreement(matrix: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for candidate_id, row in matrix.iterrows():
        labels = row.dropna()
        counts = labels.value_counts()
        n_models = len(labels)
        n_unique = counts.size
        modal_label = counts.index[0] if not counts.empty else ""
        modal_n = int(counts.iloc[0]) if not counts.empty else 0
        rows.append({
            "candidate_id": candidate_id,
            "n_models_with_prediction": n_models,
            "n_unique_labels": n_unique,
            "unanimous": bool(n_models > 1 and n_unique == 1),
            "modal_label": modal_label,
            "modal_model_count": modal_n,
            "agreement_fraction": modal_n / n_models if n_models else np.nan,
            **{f"prediction__{model}": row.get(model, np.nan) for model in matrix.columns},
        })
    return pd.DataFrame(rows)


def plot_status_rates(summary: pd.DataFrame, out_dir: Path) -> None:
    plot_df = summary.set_index("model")[["valid_rate", "review_rate", "invalid_rate"]]
    ax = plot_df.plot(kind="bar", stacked=True, figsize=(10, 6))
    ax.set_ylabel("Proportion of candidates")
    ax.set_xlabel("")
    ax.set_ylim(0, 1)
    ax.set_title("Validation outcome by model")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_dir / "validation_outcome_by_model.png", dpi=300)
    plt.close()


def plot_label_distribution(labels: pd.DataFrame, out_dir: Path) -> None:
    if labels.empty:
        return
    pivot = labels.pivot(index="model_name", columns="relation_status", values="proportion").fillna(0)
    ordered = [c for c in RELATION_ORDER if c in pivot.columns]
    remaining = [c for c in pivot.columns if c not in ordered]
    pivot = pivot[ordered + remaining]
    ax = pivot.plot(kind="bar", figsize=(10, 6))
    ax.set_ylabel("Proportion of usable predictions")
    ax.set_xlabel("")
    ax.set_title("Relation-label distribution by model")
    plt.xticks(rotation=30, ha="right")
    plt.legend(title="Relation status")
    plt.tight_layout()
    plt.savefig(out_dir / "relation_label_distribution.png", dpi=300)
    plt.close()


def plot_confidence(summary: pd.DataFrame, out_dir: Path) -> None:
    plot_df = summary[["model", "mean_confidence"]].dropna()
    if plot_df.empty:
        return
    ax = plot_df.set_index("model").plot(kind="bar", legend=False, figsize=(9, 6))
    ax.set_ylabel("Mean model confidence")
    ax.set_xlabel("")
    ax.set_ylim(0, 1)
    ax.set_title("Mean confidence by model")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_dir / "mean_confidence_by_model.png", dpi=300)
    plt.close()


def plot_kappa(pairwise: pd.DataFrame, model_names: List[str], out_dir: Path) -> None:
    if pairwise.empty:
        return
    n = len(model_names)
    mat = np.full((n, n), np.nan)
    np.fill_diagonal(mat, 1.0)
    idx = {m: i for i, m in enumerate(model_names)}
    for _, row in pairwise.iterrows():
        i = idx[row["model_1"]]
        j = idx[row["model_2"]]
        mat[i, j] = row["cohen_kappa"]
        mat[j, i] = row["cohen_kappa"]

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(mat, vmin=-1, vmax=1)
    ax.set_xticks(range(n), model_names, rotation=35, ha="right")
    ax.set_yticks(range(n), model_names)
    ax.set_title("Pairwise Cohen's kappa")
    for i in range(n):
        for j in range(n):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Cohen's kappa")
    plt.tight_layout()
    plt.savefig(out_dir / "pairwise_cohen_kappa.png", dpi=300)
    plt.close()


def evaluate_against_gold(
    matrix: pd.DataFrame,
    gold_path: Path,
    out_dir: Path,
) -> Optional[pd.DataFrame]:
    gold = pd.read_csv(gold_path, dtype={"candidate_id": str}, low_memory=False)

    label_col = None
    for candidate in ["gold_relation_status", "relation_status", "gold_label"]:
        if candidate in gold.columns:
            label_col = candidate
            break
    if label_col is None:
        raise ValueError(
            "Gold file must contain one of: gold_relation_status, relation_status, gold_label"
        )

    gold = gold[["candidate_id", label_col]].copy()
    gold.columns = ["candidate_id", "gold_relation_status"]
    gold["candidate_id"] = gold["candidate_id"].astype(str)
    gold["gold_relation_status"] = gold["gold_relation_status"].map(clean_text)
    gold = gold[gold["gold_relation_status"] != ""].drop_duplicates("candidate_id")

    rows = []
    for model in matrix.columns:
        pred = matrix[[model]].reset_index().rename(columns={model: "prediction"})
        merged = gold.merge(pred, on="candidate_id", how="inner").dropna(subset=["prediction"])
        if merged.empty:
            continue

        y_true = merged["gold_relation_status"]
        y_pred = merged["prediction"]

        rows.append({
            "model": model,
            "n_evaluated": len(merged),
            "accuracy": accuracy_score(y_true, y_pred),
            "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        })

        report = pd.DataFrame(
            classification_report(
                y_true,
                y_pred,
                labels=RELATION_ORDER,
                output_dict=True,
                zero_division=0,
            )
        ).T.reset_index().rename(columns={"index": "label"})
        report.insert(0, "model", model)
        report.to_csv(out_dir / f"classification_report__{model}.csv", index=False)

        cm = confusion_matrix(y_true, y_pred, labels=RELATION_ORDER)
        cm_df = pd.DataFrame(cm, index=RELATION_ORDER, columns=RELATION_ORDER)
        cm_df.to_csv(out_dir / f"confusion_matrix__{model}.csv")

    if not rows:
        return None

    metrics = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    metrics.to_csv(out_dir / "gold_standard_model_metrics.csv", index=False)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare LLM relation-extraction outputs across model folders."
    )
    parser.add_argument(
        "--output-root",
        default="relation_extraction/output",
        help="Folder containing relation_candidates.csv and one subfolder per model.",
    )
    parser.add_argument(
        "--analysis-dir",
        default="relation_extraction/output/model_comparison",
        help="Folder in which comparison tables and plots will be written.",
    )
    parser.add_argument(
        "--gold",
        default=None,
        help="Optional manually annotated CSV containing candidate_id and gold_relation_status.",
    )
    args = parser.parse_args()

    output_root = Path(args.output_root)
    analysis_dir = Path(args.analysis_dir)
    analysis_dir.mkdir(parents=True, exist_ok=True)

    models = discover_models(output_root)
    if not models:
        raise FileNotFoundError(
            f"No model folders containing {MODEL_FILES['raw']} were found under {output_root}"
        )

    print("Models found:")
    for model in models:
        print(f"  - {model}")

    all_raw_parts = []
    all_validated_parts = []
    summaries = []

    for model_name, model_dir in models.items():
        raw, validated = load_model_outputs(model_name, model_dir)
        if raw.empty:
            continue
        all_raw_parts.append(raw)
        all_validated_parts.append(validated)
        summaries.append(model_summary(model_name, raw, validated))

    all_raw = pd.concat(all_raw_parts, ignore_index=True, sort=False)
    all_validated = pd.concat(all_validated_parts, ignore_index=True, sort=False)
    summary = pd.DataFrame(summaries).sort_values("model")

    summary.to_csv(analysis_dir / "model_summary.csv", index=False)
    all_validated.to_csv(analysis_dir / "all_models_validated_long.csv", index=False)

    labels = make_label_distribution(all_validated)
    labels.to_csv(analysis_dir / "relation_label_distribution.csv", index=False)

    evidence = make_category_distribution(all_validated, "evidence_type")
    evidence.to_csv(analysis_dir / "evidence_type_distribution.csv", index=False)

    context = make_category_distribution(all_validated, "infection_context")
    context.to_csv(analysis_dir / "infection_context_distribution.csv", index=False)

    validation_issues = make_issue_counts(all_validated, "validation_issues")
    validation_issues.to_csv(analysis_dir / "validation_issue_counts.csv", index=False)

    review_reasons = make_issue_counts(all_validated, "review_reasons")
    review_reasons.to_csv(analysis_dir / "review_reason_counts.csv", index=False)

    matrix = prediction_matrix(all_validated)
    matrix.to_csv(analysis_dir / "prediction_matrix.csv")

    pairwise = pairwise_agreement(matrix)
    pairwise.to_csv(analysis_dir / "pairwise_model_agreement.csv", index=False)

    agreement = candidate_agreement(matrix)
    agreement.to_csv(analysis_dir / "candidate_level_agreement.csv", index=False)

    disagreements = agreement[
        (agreement["n_models_with_prediction"] >= 2)
        & (~agreement["unanimous"])
    ].sort_values(
        ["agreement_fraction", "n_models_with_prediction"],
        ascending=[True, False],
    )
    disagreements.to_csv(analysis_dir / "candidates_with_model_disagreement.csv", index=False)

    plot_status_rates(summary, analysis_dir)
    plot_label_distribution(labels, analysis_dir)
    plot_confidence(summary, analysis_dir)
    plot_kappa(pairwise, list(matrix.columns), analysis_dir)

    if args.gold:
        evaluate_against_gold(matrix, Path(args.gold), analysis_dir)

    print()
    print("Model summary:")
    print(summary.to_string(index=False))
    print()
    print(f"Saved comparison outputs to: {analysis_dir}")


if __name__ == "__main__":
    main()
