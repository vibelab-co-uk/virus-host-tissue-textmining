
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_confusion_matrix(cm, labels, title, path):
    fig, ax = plt.subplots(
        figsize=(max(6, len(labels) * 1.2), max(5, len(labels)))
    )

    image = ax.imshow(cm)

    ax.set_xticks(
        range(len(labels)),
        labels=labels,
        rotation=45,
        ha="right",
    )
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    ax.set_title(title)

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate relation extraction predictions against gold labels."
    )
    parser.add_argument(
        "--config",
        default="config/relation_extraction.yml",
    )

    args = parser.parse_args()
    cfg = load_yaml(args.config)

    eval_cfg = cfg["evaluation"]
    gold_path = Path(eval_cfg["gold_file"])
    pred_path = Path(eval_cfg["prediction_file"])
    output_dir = Path(cfg["output"]["evaluation_dir"])

    output_dir.mkdir(parents=True, exist_ok=True)

    gold = pd.read_csv(
        gold_path,
        dtype={"pmid": str},
        low_memory=False,
    )
    predictions = pd.read_csv(
        pred_path,
        dtype={"pmid": str},
        low_memory=False,
    )

    for name, df in (("Gold", gold), ("Prediction", predictions)):
        if "candidate_id" not in df.columns:
            raise ValueError(
                f"{name} file is missing required column: candidate_id"
            )

    merged = gold.merge(
        predictions,
        on="candidate_id",
        how="inner",
        suffixes=("_gold", "_pred"),
        validate="one_to_one",
    )

    merged.to_csv(
        output_dir / "matched_gold_predictions.csv",
        index=False,
    )

    coverage = pd.DataFrame([{
        "gold_rows": len(gold),
        "prediction_rows": len(predictions),
        "matched_rows": len(merged),
        "gold_coverage": len(merged) / len(gold) if len(gold) else 0.0,
    }])

    coverage.to_csv(
        output_dir / "coverage.csv",
        index=False,
    )

    summary_rows = []

    for task in eval_cfg.get("tasks", ["relation_status"]):
        gold_col = f"{task}_gold"
        pred_col = f"{task}_pred"

        if gold_col not in merged.columns or pred_col not in merged.columns:
            raise ValueError(
                f"Missing evaluation columns for {task}: "
                f"{gold_col}, {pred_col}"
            )

        task_df = merged[[gold_col, pred_col]].dropna().astype(str)

        configured_labels = cfg.get("labels", {}).get(task, [])

        observed_labels = sorted(
            set(task_df[gold_col]) | set(task_df[pred_col])
        )

        labels = [
            label for label in configured_labels
            if label in observed_labels
        ] + [
            label for label in observed_labels
            if label not in configured_labels
        ]

        report = classification_report(
            task_df[gold_col],
            task_df[pred_col],
            labels=labels,
            output_dict=True,
            zero_division=0,
        )

        report_df = (
            pd.DataFrame(report)
            .transpose()
            .reset_index()
            .rename(columns={"index": "label"})
        )

        report_df.to_csv(
            output_dir / f"{task}_classification_report.csv",
            index=False,
        )

        cm = confusion_matrix(
            task_df[gold_col],
            task_df[pred_col],
            labels=labels,
        )

        pd.DataFrame(
            cm,
            index=labels,
            columns=labels,
        ).to_csv(
            output_dir / f"{task}_confusion_matrix.csv"
        )

        save_confusion_matrix(
            cm,
            labels,
            f"{task} confusion matrix",
            output_dir / f"{task}_confusion_matrix.png",
        )

        summary_rows.append({
            "task": task,
            "n": len(task_df),
            "accuracy": accuracy_score(
                task_df[gold_col],
                task_df[pred_col],
            ),
            "macro_precision": report["macro avg"]["precision"],
            "macro_recall": report["macro avg"]["recall"],
            "macro_f1": report["macro avg"]["f1-score"],
            "weighted_f1": report["weighted avg"]["f1-score"],
        })

    pd.DataFrame(summary_rows).to_csv(
        output_dir / "evaluation_summary.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
