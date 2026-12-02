
import argparse
from pathlib import Path

import pandas as pd
import scispacy
import spacy
import yaml


def read_yaml(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def require_columns(df, required, file_label="input file"):
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            f"{file_label} is missing required columns: {missing}"
        )


def combine_text_fields(df, text_columns):
    text = df[text_columns].fillna("").astype(str)

    return (
        text.agg(". ".join, axis=1)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def get_context(doc, ent, window=5):
    left = doc[max(0, ent.start - window):ent.start].text
    right = doc[ent.end:min(len(doc), ent.end + window)].text

    return left, right


def main():
    parser = argparse.ArgumentParser(
        description="Extract UMLS-linked entities using SciSpacy."
    )
    parser.add_argument(
        "-c",
        "--config",
        default="config/umls_matching_tissues.yml",
        help="Path to YAML configuration file.",
    )

    args = parser.parse_args()
    cfg = read_yaml(args.config)

    input_file = Path(cfg["input"]["file"])
    extraction_cfg = cfg["umls_extraction"]
    output_file = Path(extraction_cfg["output_file"])

    text_columns = cfg["input"].get(
        "text_columns",
        ["title", "abstract"],
    )
    metadata_columns = cfg["input"].get(
        "metadata_columns",
        [
            "group_key",
            "virus_folder",
            "pmid",
            "title",
            "experimental_pred",
            "detection_pred",
        ],
    )

    spacy_model = extraction_cfg.get(
        "spacy_model",
        "en_core_sci_lg",
    )
    linker_name = extraction_cfg.get("linker_name", "umls")
    resolve_abbreviations = extraction_cfg.get(
        "resolve_abbreviations",
        True,
    )
    use_abbreviation_detector = extraction_cfg.get(
        "abbreviation_detector",
        True,
    )
    batch_size = int(extraction_cfg.get("batch_size", 10))
    show_only_top = bool(extraction_cfg.get("show_only_top", True))
    context_window = int(extraction_cfg.get("context_window", 5))

    if not input_file.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_file}")

    texts = pd.read_csv(input_file, dtype={"pmid": str})

    require_columns(
        texts,
        list(dict.fromkeys(metadata_columns + text_columns)),
        str(input_file),
    )

    texts["text_for_umls"] = combine_text_fields(
        texts,
        text_columns,
    )

    texts = (
        texts.loc[texts["text_for_umls"] != ""]
        .reset_index(drop=True)
    )

    nlp = spacy.load(spacy_model)

    if use_abbreviation_detector:
        if "abbreviation_detector" not in nlp.pipe_names:
            nlp.add_pipe("abbreviation_detector")

    if "scispacy_linker" not in nlp.pipe_names:
        nlp.add_pipe(
            "scispacy_linker",
            config={
                "resolve_abbreviations": resolve_abbreviations,
                "linker_name": linker_name,
            },
        )

    linker = nlp.get_pipe("scispacy_linker")
    umls_rows = []

    docs = nlp.pipe(
        texts["text_for_umls"],
        batch_size=batch_size,
    )

    for row, doc in zip(texts.itertuples(index=False), docs):
        metadata_values = [
            getattr(row, col)
            for col in metadata_columns
        ]

        for ent in doc.ents:
            if not ent._.kb_ents:
                continue

            left_context, right_context = get_context(
                doc,
                ent,
                context_window,
            )

            for ent_id, score in ent._.kb_ents:
                kb_entity = linker.kb.cui_to_entity[ent_id]

                umls_rows.append(
                    metadata_values + [
                        ent.text,
                        kb_entity.canonical_name,
                        ent_id,
                        ",".join(kb_entity.types),
                        score,
                        ent.start,
                        ent.end,
                        ent.start_char,
                        ent.end_char,
                        len(ent.text.split()),
                        ent.sent.text,
                        left_context,
                        right_context,
                    ]
                )

                if show_only_top:
                    break

    output_columns = metadata_columns + [
        "text",
        "Canonical Name",
        "Concept ID",
        "TUI(s)",
        "Score",
        "start",
        "end",
        "start_char",
        "end_char",
        "n_words",
        "sentence",
        "left_context",
        "right_context",
    ]

    umls = pd.DataFrame(umls_rows, columns=output_columns)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    umls.to_csv(output_file, index=False)


if __name__ == "__main__":
    main()
