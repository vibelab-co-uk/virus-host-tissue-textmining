
import argparse
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from transformers import AutoTokenizer


PROMPT_FIELDS = [
    "virus_name",
    "host_normalized_name",
    "host_mention",
    "tissue_canonical_name",
    "tissue_mention",
    "evidence_context",
]


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def clean(value):
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def load_tokenizer(model_cfg, llm_cfg):
    model_dir = Path(model_cfg["local_model_dir"])

    if not model_dir.exists():
        raise FileNotFoundError(model_dir)

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        local_files_only=llm_cfg.get("local_files_only", True),
        trust_remote_code=llm_cfg.get("trust_remote_code", False),
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


def tokenize_chunk(chunk, tokenizer, prompt_template, max_tokens):
    token_ids = []
    input_lengths = []

    for row in chunk.to_dict("records"):
        fields = {
            field: clean(row.get(field))
            for field in PROMPT_FIELDS
        }

        prompt = prompt_template.format(**fields)

        messages = [
            {"role": "user", "content": prompt}
        ]

        if tokenizer.chat_template:
            ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                truncation=True,
                max_length=max_tokens,
            )
        else:
            ids = tokenizer(
                prompt,
                truncation=True,
                max_length=max_tokens,
                add_special_tokens=True,
            )["input_ids"]

        token_ids.append(json.dumps(ids))
        input_lengths.append(len(ids))

    chunk["input_ids_json"] = token_ids
    chunk["input_length"] = input_lengths

    return chunk


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="config/relation_extraction.yml",
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()
    cfg = load_yaml(args.config)

    if args.model not in cfg["models"]:
        raise ValueError(
            f"Unknown model: {args.model}. "
            f"Available: {list(cfg['models'])}"
        )

    model_cfg = cfg["models"][args.model]
    llm_cfg = cfg["llm"]
    token_cfg = cfg.get("tokenization", {})

    input_path = Path(cfg["output"]["candidate_file"])
    output_path = Path(model_cfg["tokenized_file"])
    prompt_path = Path(llm_cfg["prompt_file"])

    chunk_size = int(token_cfg.get("chunk_size", 1000))
    max_tokens = int(token_cfg.get("max_input_tokens", 4096))
    compression = token_cfg.get(
        "parquet_compression", "zstd"
    )

    if chunk_size < 1 or max_tokens < 1:
        raise ValueError("Tokenization settings must be positive")

    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    if not prompt_path.is_file():
        raise FileNotFoundError(prompt_path)

    if output_path.exists():
        raise FileExistsError(output_path)

    prompt_template = prompt_path.read_text(
        encoding="utf-8"
    ).strip()

    tokenizer = load_tokenizer(model_cfg, llm_cfg)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    reader = pd.read_csv(
        input_path,
        chunksize=chunk_size,
        dtype={"candidate_id": str, "pmid": str},
        low_memory=False,
    )

    writer = None
    processed = 0

    try:
        for chunk in reader:
            if args.limit is not None:
                remaining = args.limit - processed

                if remaining <= 0:
                    break

                chunk = chunk.head(remaining).copy()

            missing = set(PROMPT_FIELDS) - set(chunk.columns)

            if missing:
                raise ValueError(
                    f"Missing candidate columns: {sorted(missing)}"
                )

            chunk = tokenize_chunk(
                chunk.copy(),
                tokenizer,
                prompt_template,
                max_tokens,
            )

            table = pa.Table.from_pandas(
                chunk,
                preserve_index=False,
            )

            if writer is None:
                writer = pq.ParquetWriter(
                    output_path,
                    table.schema,
                    compression=compression,
                )

            writer.write_table(table)
            processed += len(chunk)

    finally:
        if writer is not None:
            writer.close()

    
    


if __name__ == "__main__":
    main()
