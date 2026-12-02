
import argparse
import re
from pathlib import Path

import pandas as pd
import yaml


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def normalize_space(value):
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return re.sub(r"\s+", " ", str(value)).strip()


def as_bool(value):
    if isinstance(value, bool):
        return value

    return normalize_space(value).lower() in {"true", "1", "yes", "y"}


def quote_in_context(quote, context):
    quote = normalize_space(quote).lower()
    context = normalize_space(context).lower()

    return bool(quote) and quote in context


def main():
    parser = argparse.ArgumentParser(
        description="Validate structured LLM relation outputs."
    )
    parser.add_argument(
        "--config",
        default="config/relation_extraction.yml",
    )

    args = parser.parse_args()
    cfg = load_yaml(args.config)

    input_path = Path(cfg["output"]["llm_output_file"])
    df = pd.read_csv(
        input_path,
        dtype={"pmid": str},
        low_memory=False,
    )

    labels = cfg["labels"]
    allowed_relation = set(labels["relation_status"])
    allowed_evidence = set(labels["evidence_type"])
    allowed_context = set(labels["infection_context"])

    val_cfg = cfg.get("validation", {})
    quote_required_for = set(val_cfg.get("require_quote_for", []))
    require_quote_in_context = bool(
        val_cfg.get("require_quote_in_context", True)
    )
    confidence_min = float(val_cfg.get("confidence_min", 0.0))
    confidence_max = float(val_cfg.get("confidence_max", 1.0))

    validated_rows = []
    seen_ids = set()

    for _, row in df.iterrows():
        issues = []
        review_reasons = []

        candidate_id = normalize_space(row.get("candidate_id"))

        if not candidate_id:
            issues.append("missing_candidate_id")
        elif candidate_id in seen_ids:
            issues.append("duplicate_candidate_id")

        if candidate_id:
            seen_ids.add(candidate_id)

        if not as_bool(row.get("parse_success")):
            issues.append("json_parse_failed")

        relation_status = normalize_space(row.get("relation_status"))
        evidence_type = normalize_space(row.get("evidence_type"))
        infection_context = normalize_space(row.get("infection_context"))
        evidence_quote = normalize_space(row.get("evidence_quote"))
        evidence_context = normalize_space(row.get("evidence_context"))

        if relation_status not in allowed_relation:
            issues.append("invalid_relation_status")

        if evidence_type not in allowed_evidence:
            issues.append("invalid_evidence_type")

        if infection_context not in allowed_context:
            issues.append("invalid_infection_context")

        if relation_status in quote_required_for and not evidence_quote:
            issues.append("missing_required_evidence_quote")

        if evidence_quote and require_quote_in_context:
            if not quote_in_context(evidence_quote, evidence_context):
                issues.append("evidence_quote_not_in_context")

        confidence_text = normalize_space(row.get("llm_confidence"))

        try:
            confidence = float(confidence_text)

            if not confidence_min <= confidence <= confidence_max:
                issues.append("confidence_out_of_range")

        except ValueError:
            confidence = None
            issues.append("invalid_confidence")

        if relation_status == "not_asserted" and evidence_type != "none":
            review_reasons.append("not_asserted_with_non_none_evidence")

        if relation_status in {"positive", "negative"} and evidence_type == "none":
            review_reasons.append("asserted_relation_with_none_evidence")

        if as_bool(row.get("llm_requires_manual_review")):
            review_reasons.append("model_requested_manual_review")

        if row.get("candidate_scope") == "article_level_fallback":
            review_reasons.append("article_level_fallback_candidate")

        validation_status = (
            "invalid" if issues
            else "review" if review_reasons
            else "valid"
        )

        validated_rows.append({
            **row.to_dict(),
            "validation_status": validation_status,
            "validation_issues": "; ".join(issues),
            "review_reasons": "; ".join(review_reasons),
            "validated_confidence": confidence,
        })

    validated = pd.DataFrame(
        validated_rows,
        columns=[
            *df.columns,
            "validation_status",
            "validation_issues",
            "review_reasons",
            "validated_confidence",
        ],
    )

    output_files = {
        "valid": cfg["output"]["valid_output_file"],
        "review": cfg["output"]["review_output_file"],
        "invalid": cfg["output"]["invalid_output_file"],
    }

    for status, filename in output_files.items():
        output_path = Path(filename)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        validated.loc[
            validated["validation_status"] == status
        ].to_csv(output_path, index=False)


if __name__ == "__main__":
    main()
