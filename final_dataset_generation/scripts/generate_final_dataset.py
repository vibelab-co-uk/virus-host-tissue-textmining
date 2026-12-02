import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def clean(value: Any) -> str:
    if pd.isna(value):
        return ""

    return str(value).strip()


def as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value

    value = clean(value).lower()

    if value in {"true", "1", "yes"}:
        return True

    if value in {"false", "0", "no"}:
        return False

    return None


def normalise_status(
    value: Any,
    valid_relation_statuses: set[str],
) -> str:

    value = clean(value).lower()

    if value in valid_relation_statuses:
        return value

    return ""


def get_candidate_metadata(
    model_predictions: pd.DataFrame,
) -> pd.DataFrame:
    """
    Reduce the long-format model result file to one row per candidate,
    retaining biological, article, host, tissue, and evidence metadata.
    """

    metadata_columns = [
        "group_key",
        "virus_folder",
        "pmid",
        "candidate_id",
        "virus_name",
        "title",
        "abstract",
        "host_mention",
        "host_normalized_name",
        "host_taxid",
        "host_rank",
        "host_confidence",
        "host_sentence",
        "host_sentence_index",
        "tissue_mention",
        "tissue_canonical_name",
        "tissue_umls_id",
        "tissue_uberon_id",
        "anatomical_system",
        "tissue_sentence",
        "tissue_sentence_index",
        "candidate_scope",
        "sentence_distance",
        "evidence_context",
    ]

    metadata_columns = [
        column
        for column in metadata_columns
        if column in model_predictions.columns
    ]

    if "candidate_id" not in metadata_columns:
        raise ValueError(
            "Model results do not contain candidate_id."
        )

    metadata = (
        model_predictions[
            metadata_columns
        ]
        .drop_duplicates(
            subset="candidate_id",
            keep="first",
        )
        .copy()
    )

    return metadata


def prepare_agreement(
    agreement: pd.DataFrame,
    valid_relation_statuses: set[str],
) -> pd.DataFrame:
    """
    Clean and standardise candidate-level model agreement results.
    """

    required = {
        "candidate_id",
        "n_models_with_prediction",
        "n_unique_labels",
        "unanimous",
        "modal_label",
        "modal_model_count",
        "agreement_fraction",
    }

    missing = required - set(agreement.columns)

    if missing:
        raise ValueError(
            "Candidate agreement file is missing columns: "
            f"{sorted(missing)}"
        )

    agreement = agreement.copy()

    agreement["candidate_id"] = (
        agreement["candidate_id"]
        .astype(str)
        .str.strip()
    )

    duplicates = agreement["candidate_id"].duplicated(
        keep=False
    )

    if duplicates.any():
        duplicate_ids = (
            agreement.loc[
                duplicates,
                "candidate_id",
            ]
            .drop_duplicates()
            .tolist()
        )

        raise ValueError(
            "Duplicate candidate IDs found in candidate "
            "agreement file:\n"
            f"{duplicate_ids[:20]}"
        )

    agreement["modal_label"] = (
        agreement["modal_label"]
        .apply(
            lambda value: normalise_status(
                value,
                valid_relation_statuses,
            )
        )
    )

    agreement = agreement.rename(
        columns={
            "modal_label": "model_modal_label",
            "modal_model_count": "model_modal_count",
            "agreement_fraction":
                "model_agreement_fraction",
            "unanimous": "model_unanimous",
        }
    )

    return agreement


def prepare_adjudications(
    adjudications: pd.DataFrame,
    valid_relation_statuses: set[str],
) -> pd.DataFrame:
    """
    Clean disagreement-agent results and prefix adjudication fields.
    """

    required = {
        "candidate_id",
        "final_relation_status",
    }

    missing = required - set(adjudications.columns)

    if missing:
        raise ValueError(
            "Adjudication file is missing columns: "
            f"{sorted(missing)}"
        )

    adjudications = adjudications.copy()

    adjudications["candidate_id"] = (
        adjudications["candidate_id"]
        .astype(str)
        .str.strip()
    )

    duplicates = adjudications["candidate_id"].duplicated(
        keep=False
    )

    if duplicates.any():
        duplicate_ids = (
            adjudications.loc[
                duplicates,
                "candidate_id",
            ]
            .drop_duplicates()
            .tolist()
        )

        raise ValueError(
            "Duplicate candidate IDs found in adjudication file:\n"
            f"{duplicate_ids[:20]}"
        )

    adjudications["final_relation_status"] = (
        adjudications["final_relation_status"]
        .apply(
            lambda value: normalise_status(
                value,
                valid_relation_statuses,
            )
        )
    )

    keep_columns = [
        "candidate_id",
        "database_current_species",
        "virus_names",
        "virus_abbreviations",
        "historical_species_names",
        "abolished_species_names",
        "pubmed_terms",
        "virus_query_match",
        "adjudicator_model_id",
        "adjudicator_model_revision",
        "adjudication_method",
        "virus_name_approved",
        "matched_virus_name",
        "virus_identity_status",
        "single_agent_parse_error",
        "single_agent_validation_issues",
        "single_agent_output_valid",
        "adjudicated_virus_match",
        "adjudicated_host_match",
        "adjudicated_tissue_match",
        "adjudicated_joint_binding",
        "final_relation_status",
        "adjudicated_anatomical_specificity",
        "adjudicated_include_anatomical_relation",
        "adjudicated_evidence_type",
        "adjudicated_infection_context",
        "adjudicated_evidence_quote",
        "adjudicated_confidence",
        "requires_manual_review",
        "resolution_status",
        "adjudicator_reason",
    ]

    keep_columns = [
        column
        for column in keep_columns
        if column in adjudications.columns
    ]

    adjudications = adjudications[
        keep_columns
    ].copy()

    rename_map = {
        column: f"adjudication__{column}"
        for column in adjudications.columns
        if column != "candidate_id"
    }

    adjudications = adjudications.rename(
        columns=rename_map
    )

    return adjudications


def assign_final_decision(
    row: pd.Series,
    valid_relation_statuses: set[str],
    unresolved_label: str,
    adjudication_overrides_model_consensus: bool,
) -> pd.Series:
    """
    Assign the authoritative final relation status.

    If a candidate has been adjudicated, the adjudication result overrides
    the model consensus when configured to do so.

    Candidates without adjudication use the candidate-level model modal label.
    """

    adjudicator_model = clean(
        row.get(
            "adjudication__adjudicator_model_id"
        )
    )

    adjudication_status = normalise_status(
        row.get(
            "adjudication__final_relation_status"
        ),
        valid_relation_statuses,
    )

    model_status = normalise_status(
        row.get("model_modal_label"),
        valid_relation_statuses,
    )

    was_adjudicated = adjudicator_model != ""

    if (
        was_adjudicated
        and adjudication_overrides_model_consensus
    ):
        if adjudication_status:
            return pd.Series(
                {
                    "was_adjudicated": True,
                    "final_relation_status":
                        adjudication_status,
                    "final_decision_source":
                        "disagreement_agent",
                }
            )

        return pd.Series(
            {
                "was_adjudicated": True,
                "final_relation_status":
                    unresolved_label,
                "final_decision_source":
                    "disagreement_agent_unresolved",
            }
        )

    if model_status:
        model_unanimous = as_bool(
            row.get("model_unanimous")
        )

        if model_unanimous is True:
            decision_source = "model_unanimous"
        else:
            decision_source = "model_consensus"

        return pd.Series(
            {
                "was_adjudicated":
                    was_adjudicated,
                "final_relation_status":
                    model_status,
                "final_decision_source":
                    decision_source,
            }
        )

    if was_adjudicated and adjudication_status:
        return pd.Series(
            {
                "was_adjudicated": True,
                "final_relation_status":
                    adjudication_status,
                "final_decision_source":
                    "disagreement_agent",
            }
        )

    return pd.Series(
        {
            "was_adjudicated":
                was_adjudicated,
            "final_relation_status":
                unresolved_label,
            "final_decision_source":
                "no_final_decision",
        }
    )


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Generate the final candidate-level "
            "virus-host-tissue relation datasets."
        )
    )

    parser.add_argument(
        "--config",
        default="config/final_dataset_generation.yml",
    )

    args = parser.parse_args()

    cfg = load_yaml(args.config)

    input_cfg = cfg["input"]
    output_cfg = cfg["output"]
    decision_cfg = cfg["final_decision"]

    model_path = Path(
        input_cfg["model_results_file"]
    )

    agreement_path = Path(
        input_cfg["candidate_agreement_file"]
    )

    adjudication_path = Path(
        input_cfg["adjudicated_candidates_file"]
    )

    output_dir = Path(
        output_cfg["output_dir"]
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_output = (
        output_dir
        / output_cfg["all_candidates_file"]
    )

    positive_output = (
        output_dir
        / output_cfg["positive_relations_file"]
    )

    manual_review_output = (
        output_dir
        / output_cfg["manual_review_file"]
    )

    valid_relation_statuses = set(
        decision_cfg["valid_relation_statuses"]
    )

    positive_label = decision_cfg.get(
        "positive_label",
        "positive",
    )

    unresolved_label = decision_cfg.get(
        "unresolved_label",
        "manual_review",
    )

    adjudication_overrides = bool(
        decision_cfg.get(
            "adjudication_overrides_model_consensus",
            True,
        )
    )

    print("\nReading model results:")
    print(model_path)

    model_predictions = pd.read_csv(
        model_path,
        dtype={
            "candidate_id": str,
            "pmid": str,
            "group_key": str,
        },
        low_memory=False,
    )

    required_model_columns = {
        "candidate_id",
        "model_name",
    }

    missing_model_columns = (
        required_model_columns
        - set(model_predictions.columns)
    )

    if missing_model_columns:
        raise ValueError(
            "Model result file is missing columns: "
            f"{sorted(missing_model_columns)}"
        )

    model_predictions["candidate_id"] = (
        model_predictions["candidate_id"]
        .astype(str)
        .str.strip()
    )

    print(
        f"Model rows: "
        f"{len(model_predictions):,}"
    )

    print(
        f"Unique candidates: "
        f"{model_predictions['candidate_id'].nunique():,}"
    )

    metadata = get_candidate_metadata(
        model_predictions
    )

    print("\nReading candidate-level agreement:")
    print(agreement_path)

    agreement = pd.read_csv(
        agreement_path,
        dtype={
            "candidate_id": str,
        },
        low_memory=False,
    )

    agreement = prepare_agreement(
        agreement,
        valid_relation_statuses,
    )

    print(
        f"Agreement candidates: "
        f"{len(agreement):,}"
    )

    metadata_ids = set(
        metadata["candidate_id"]
    )

    agreement_ids = set(
        agreement["candidate_id"]
    )

    missing_from_agreement = (
        metadata_ids
        - agreement_ids
    )

    extra_in_agreement = (
        agreement_ids
        - metadata_ids
    )

    if missing_from_agreement:
        raise ValueError(
            f"{len(missing_from_agreement):,} candidates "
            "from the model results are missing from the "
            "candidate agreement file.\n"
            f"Examples: "
            f"{sorted(missing_from_agreement)[:20]}"
        )

    if extra_in_agreement:
        raise ValueError(
            f"{len(extra_in_agreement):,} candidates "
            "from the candidate agreement file do not exist "
            "in the model result file.\n"
            f"Examples: "
            f"{sorted(extra_in_agreement)[:20]}"
        )

    final = metadata.merge(
        agreement,
        on="candidate_id",
        how="inner",
        validate="one_to_one",
    )

    print("\nReading disagreement adjudications:")
    print(adjudication_path)

    adjudications = pd.read_csv(
        adjudication_path,
        dtype={
            "candidate_id": str,
            "pmid": str,
            "group_key": str,
        },
        low_memory=False,
    )

    adjudications = prepare_adjudications(
        adjudications,
        valid_relation_statuses,
    )

    print(
        f"Adjudicated candidates: "
        f"{len(adjudications):,}"
    )

    adjudication_ids = set(
        adjudications["candidate_id"]
    )

    unknown_adjudications = (
        adjudication_ids
        - set(final["candidate_id"])
    )

    if unknown_adjudications:
        raise ValueError(
            f"{len(unknown_adjudications):,} adjudicated "
            "candidate IDs do not exist in the candidate "
            "agreement/model data.\n"
            f"Examples: "
            f"{sorted(unknown_adjudications)[:20]}"
        )

    final = final.merge(
        adjudications,
        on="candidate_id",
        how="left",
        validate="one_to_one",
    )

    decisions = final.apply(
        lambda row: assign_final_decision(
            row=row,
            valid_relation_statuses=
                valid_relation_statuses,
            unresolved_label=
                unresolved_label,
            adjudication_overrides_model_consensus=
                adjudication_overrides,
        ),
        axis=1,
    )

    final = pd.concat(
        [
            final,
            decisions,
        ],
        axis=1,
    )

    first_columns = [
        "candidate_id",
        "group_key",
        "virus_folder",
        "pmid",
        "virus_name",
        "host_mention",
        "host_normalized_name",
        "host_taxid",
        "host_rank",
        "tissue_mention",
        "tissue_canonical_name",
        "tissue_umls_id",
        "tissue_uberon_id",
        "anatomical_system",
        "final_relation_status",
        "final_decision_source",
        "was_adjudicated",
        "model_modal_label",
        "model_modal_count",
        "model_agreement_fraction",
        "model_unanimous",
        "n_models_with_prediction",
        "n_unique_labels",
    ]

    first_columns = [
        column
        for column in first_columns
        if column in final.columns
    ]

    remaining_columns = [
        column
        for column in final.columns
        if column not in first_columns
    ]

    final = final[
        first_columns
        + remaining_columns
    ]

    final.to_csv(
        all_output,
        index=False,
    )

    positive = final[
        final["final_relation_status"]
        == positive_label
    ].copy()

    positive.to_csv(
        positive_output,
        index=False,
    )

    manual_review = final[
        final["final_relation_status"]
        == unresolved_label
    ].copy()

    manual_review.to_csv(
        manual_review_output,
        index=False,
    )



    print(
        f"\nTotal candidates: "
        f"{len(final):,}"
    )

    print(
        f"Adjudicated candidates: "
        f"{int(final['was_adjudicated'].sum()):,}"
    )

    print("\nFinal relation status:")

    print(
        final[
            "final_relation_status"
        ]
        .value_counts(
            dropna=False
        )
        .to_string()
    )

    print("\nFinal decision source:")

    print(
        final[
            "final_decision_source"
        ]
        .value_counts(
            dropna=False
        )
        .to_string()
    )

    print(
        f"\nPositive relations: "
        f"{len(positive):,}"
    )

    print(
        f"Manual-review candidates: "
        f"{len(manual_review):,}"
    )

    print("\nOutputs:")

    print(
        f"  All candidates: "
        f"{all_output}"
    )

    print(
        f"  Positive relations: "
        f"{positive_output}"
    )

    print(
        f"  Manual review: "
        f"{manual_review_output}"
    )


if __name__ == "__main__":
    main()
