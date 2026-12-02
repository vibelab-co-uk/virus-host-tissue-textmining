
import argparse
import csv
import json
import os
from pathlib import Path

import pyarrow.parquet as pq
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


OUTPUT_FIELDS = [
    "model_id",
    "candidate_id",
    "pmid",
    "virus_name",
    "host_normalized_name",
    "tissue_canonical_name",
    "evidence_context",
    "input_length",
    "raw_model_output",
    "parse_success",
    "parse_error",
    "relation_status",
    "anatomical_specificity",
    "include_anatomical_relation",
    "evidence_type",
    "infection_context",
    "evidence_quote",
    "llm_confidence",
    "llm_requires_manual_review",
    "llm_reason",
]


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def extract_json(text):
    start = text.find("{")
    end = text.rfind("}")

    if start < 0 or end < start:
        raise ValueError("No JSON object found")

    result = json.loads(text[start:end + 1])

    if not isinstance(result, dict):
        raise ValueError("JSON output is not an object")

    return result


def load_model(cfg):
    model_path = Path(cfg["local_model_dir"])
    trust_remote_code = bool(cfg.get("trust_remote_code", False))

    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(
            f"Model configuration not found: {model_path}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        revision=cfg.get("revision"),
        local_files_only=cfg.get("local_files_only", True),
        trust_remote_code=trust_remote_code,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    model_kwargs = {
        "device_map": cfg.get("device_map", "auto"),
        "dtype": cfg.get("torch_dtype", "auto"),
        "local_files_only": cfg.get("local_files_only", True),
        "trust_remote_code": trust_remote_code,
    }

    if cfg.get("revision"):
        model_kwargs["revision"] = cfg["revision"]

    if cfg.get("load_in_4bit", False):
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        **model_kwargs,
    )

    model.eval()

    return tokenizer, model


def validate_tokens(token_ids, tokenizer, candidate_id):
    if (
        not isinstance(token_ids, list)
        or not token_ids
        or not all(
            isinstance(token, int) and not isinstance(token, bool)
            for token in token_ids
        )
    ):
        raise ValueError(
            f"Invalid token IDs for candidate {candidate_id}"
        )

    if min(token_ids) < 0 or max(token_ids) >= len(tokenizer):
        raise ValueError(
            f"Token IDs outside tokenizer vocabulary: {candidate_id}"
        )

    decoded = tokenizer.decode(
        token_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )

    if not decoded.strip():
        raise ValueError(
            f"Empty tokenized prompt: {candidate_id}"
        )


def generate_one(tokenizer, model, token_ids, cfg):
    input_ids = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=next(model.parameters()).device,
    )

    temperature = float(cfg.get("temperature", 0.0))

    generation_kwargs = {
        "max_new_tokens": int(cfg.get("max_new_tokens", 256)),
        "repetition_penalty": float(
            cfg.get("repetition_penalty", 1.0)
        ),
        "do_sample": temperature > 0,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }

    if temperature > 0:
        generation_kwargs["temperature"] = temperature
        generation_kwargs["top_p"] = float(cfg.get("top_p", 1.0))

    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            **generation_kwargs,
        )

    output_tokens = generated[0, input_ids.shape[1]:]

    return tokenizer.decode(
        output_tokens,
        skip_special_tokens=True,
    ).strip()


def load_completed(output_path, model_id):
    completed = set()

    if not output_path.exists():
        return completed

    with output_path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as f:
        reader = csv.DictReader(f)

        if reader.fieldnames != OUTPUT_FIELDS:
            raise ValueError(
                "Existing output columns do not match the script."
            )

        for row in reader:
            if row["model_id"] != model_id:
                raise ValueError(
                    "Existing predictions belong to another model."
                )

            completed.add(row["candidate_id"])

    return completed


def save_predictions(rows, output_path):
    if not rows:
        return

    with output_path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=OUTPUT_FIELDS,
        )

        if f.tell() == 0:
            writer.writeheader()

        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())

    rows.clear()


def build_result(row, model_id, token_ids, raw, parsed, error):
    return {
        "model_id": model_id,
        "candidate_id": str(row["candidate_id"]),
        "pmid": row.get("pmid", ""),
        "virus_name": row.get("virus_name", ""),
        "host_normalized_name": row.get(
            "host_normalized_name", ""
        ),
        "tissue_canonical_name": row.get(
            "tissue_canonical_name", ""
        ),
        "evidence_context": row.get("evidence_context", ""),
        "input_length": len(token_ids),
        "raw_model_output": raw,
        "parse_success": not bool(error),
        "parse_error": error,
        "relation_status": parsed.get("relation_status", ""),
        "anatomical_specificity": parsed.get(
            "anatomical_specificity", ""
        ),
        "include_anatomical_relation": parsed.get(
            "include_anatomical_relation", ""
        ),
        "evidence_type": parsed.get("evidence_type", ""),
        "infection_context": parsed.get("infection_context", ""),
        "evidence_quote": parsed.get("evidence_quote", ""),
        "llm_confidence": parsed.get("confidence", ""),
        "llm_requires_manual_review": parsed.get(
            "requires_manual_review", ""
        ),
        "llm_reason": parsed.get("reason", ""),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run LLM inference for virus-host-tissue relations."
    )
    parser.add_argument(
        "--config",
        default="config/relation_extraction.yml",
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--test", action="store_true")

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    cfg = load_yaml(args.config)

    if args.model not in cfg["models"]:
        parser.error(
            f"Unknown model '{args.model}'. "
            f"Available models: {', '.join(cfg['models'])}"
        )

    model_cfg = cfg["models"][args.model]
    llm_cfg = {**cfg["llm"], **model_cfg}

    model_id = llm_cfg["model_id"]
    input_path = Path(model_cfg["tokenized_file"])
    output_path = Path(model_cfg["output_file"])

    if args.test:
        output_path = output_path.with_name(
            f"{output_path.stem}_test{output_path.suffix}"
        )

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Tokenized input not found: {input_path}"
        )

    if output_path.exists() and not args.resume:
        raise FileExistsError(
            f"Output already exists: {output_path}. "
            "Use --resume to continue."
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Run on a GPU compute node."
        )

    parquet = pq.ParquetFile(input_path)

    required_columns = {
        "candidate_id",
        "input_ids_json",
        "pmid",
        "virus_name",
        "host_normalized_name",
        "tissue_canonical_name",
        "evidence_context",
    }

    missing = required_columns - set(parquet.schema_arrow.names)

    if missing:
        raise ValueError(
            f"Input Parquet is missing columns: {sorted(missing)}"
        )

    save_every = int(llm_cfg.get("save_every", 20))
    read_batch_size = int(llm_cfg.get("read_batch_size", 128))

    if save_every < 1 or read_batch_size < 1:
        raise ValueError(
            "save_every and read_batch_size must be positive."
        )

    completed = (
        load_completed(output_path, model_id)
        if args.resume
        else set()
    )

    tokenizer, model = load_model(llm_cfg)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    processed = 0
    checked = 0
    pending = []

    try:
        for batch in parquet.iter_batches(
            batch_size=read_batch_size
        ):
            for row in batch.to_pylist():
                if args.limit is not None and processed >= args.limit:
                    break

                candidate_id = str(row["candidate_id"])

                if candidate_id in completed:
                    continue

                token_ids = json.loads(row["input_ids_json"])

                if checked < 3:
                    validate_tokens(
                        token_ids,
                        tokenizer,
                        candidate_id,
                    )
                    checked += 1

                raw = ""
                parsed = {}
                error = ""

                try:
                    raw = generate_one(
                        tokenizer,
                        model,
                        token_ids,
                        llm_cfg,
                    )
                    parsed = extract_json(raw)

                except ValueError as exc:
                    error = f"{type(exc).__name__}: {exc}"

                result = build_result(
                    row,
                    model_id,
                    token_ids,
                    raw,
                    parsed,
                    error,
                )

                pending.append(result)
                completed.add(candidate_id)
                processed += 1

                if len(pending) >= save_every:
                    save_predictions(pending, output_path)

            if args.limit is not None and processed >= args.limit:
                break

    finally:
        save_predictions(pending, output_path)


if __name__ == "__main__":
    main()
