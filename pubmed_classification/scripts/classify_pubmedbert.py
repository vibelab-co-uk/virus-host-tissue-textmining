
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


def read_yaml(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def require_columns(columns, required, file_label="input file"):
    missing = [col for col in required if col not in columns]

    if missing:
        raise ValueError(
            f"{file_label} is missing required columns: {missing}. "
            f"Available columns: {list(columns)}"
        )


def tokenize_batch(batch, tokenizer, text_col, max_length):
    return tokenizer(
        batch[text_col],
        truncation=True,
        max_length=max_length,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Classify PubMed abstracts using fine-tuned PubMedBERT."
    )
    parser.add_argument(
        "-c",
        "--config",
        default="config/classification.yml",
        help="Path to YAML configuration file.",
    )

    args = parser.parse_args()
    cfg = read_yaml(args.config)

    input_csv = Path(cfg["input"]["file"])
    chunk_size = int(cfg["input"].get("chunk_size", 20000))

    classified_file = Path(cfg["output"]["classified_file"])
    detection_positive_file = Path(
        cfg["output"]["detection_positive_file"]
    )

    model_cfg = cfg["model"]
    model_dir = Path(model_cfg["dir"])
    max_length = int(model_cfg.get("max_length", 256))
    batch_size = int(model_cfg.get("batch_size", 16))
    threshold = float(model_cfg.get("threshold", 0.5))

    column_cfg = cfg["columns"]
    id_col = column_cfg.get("id_col", "pmid")
    text_col = column_cfg.get("text_col", "abstract")
    metadata_columns = column_cfg.get(
        "metadata_columns",
        ["group_key", "virus_folder", "pmid", "title", "abstract"],
    )

    labels = cfg.get("labels", ["experimental", "detection"])

    filtering_cfg = cfg.get("filtering", {})
    write_detection_positive = filtering_cfg.get(
        "write_detection_positive",
        True,
    )
    detection_label = filtering_cfg.get(
        "detection_label",
        "detection",
    )
    detection_value = int(filtering_cfg.get("detection_value", 1))
    detection_col = f"{detection_label}_pred"

    if not input_csv.exists():
        raise FileNotFoundError(f"Cannot find input CSV: {input_csv}")

    if not model_dir.exists():
        raise FileNotFoundError(f"Cannot find model directory: {model_dir}")

    classified_file.parent.mkdir(parents=True, exist_ok=True)

    if write_detection_positive:
        detection_positive_file.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)

    if model.config.num_labels != len(labels):
        raise ValueError(
            f"Model has {model.config.num_labels} labels, "
            f"but configuration specifies {len(labels)}: {labels}"
        )

    if write_detection_positive and detection_label not in labels:
        raise ValueError(
            f"Detection label '{detection_label}' is not in {labels}"
        )

    training_args = TrainingArguments(
        output_dir=str(classified_file.parent / "trainer_output"),
        per_device_eval_batch_size=batch_size,
        report_to="none",
        disable_tqdm=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=DataCollatorWithPadding(tokenizer),
    )

    classified_file.unlink(missing_ok=True)

    if write_detection_positive:
        detection_positive_file.unlink(missing_ok=True)

    classified_header_written = False
    detection_header_written = False

    csv_reader = pd.read_csv(
        input_csv,
        encoding="utf-8-sig",
        dtype={id_col: str},
        chunksize=chunk_size,
    )

    for chunk_number, df in enumerate(csv_reader, start=1):
        df.columns = df.columns.str.strip()

        if chunk_number == 1:
            require_columns(
                df.columns,
                [id_col, text_col],
                str(input_csv),
            )

        keep_cols = [
            col for col in metadata_columns
            if col in df.columns
        ]

        for col in (id_col, text_col):
            if col not in keep_cols:
                keep_cols.append(col)

        df = df[keep_cols].copy()

        df[text_col] = (
            df[text_col]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        df = df.loc[df[text_col] != ""].reset_index(drop=True)

        if df.empty:
            continue

        dataset = Dataset.from_pandas(
            df[[id_col, text_col]],
            preserve_index=False,
        )

        dataset = dataset.map(
            lambda batch: tokenize_batch(
                batch,
                tokenizer,
                text_col,
                max_length,
            ),
            batched=True,
            remove_columns=[text_col],
            load_from_cache_file=False,
            desc=None,
        )

        outputs = trainer.predict(dataset)
        logits = outputs.predictions

        probabilities = sigmoid(logits)
        predictions = (probabilities >= threshold).astype(np.int8)

        for i, label in enumerate(labels):
            df[f"{label}_prob"] = probabilities[:, i].astype(
                np.float32
            )
            df[f"{label}_pred"] = predictions[:, i]

        df.to_csv(
            classified_file,
            mode="a",
            header=not classified_header_written,
            index=False,
            encoding="utf-8-sig",
        )
        classified_header_written = True

        if write_detection_positive:
            detection_df = df.loc[
                df[detection_col] == detection_value
            ]

            if not detection_df.empty:
                detection_df.to_csv(
                    detection_positive_file,
                    mode="a",
                    header=not detection_header_written,
                    index=False,
                    encoding="utf-8-sig",
                )
                detection_header_written = True


if __name__ == "__main__":
    main()
