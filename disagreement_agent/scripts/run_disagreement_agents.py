
import argparse
import csv
import json
import os
import re
from pathlib import Path

import pandas as pd
import torch
import yaml
from transformers import AutoModelForMultimodalLM, AutoProcessor


REQUIRED_COLUMNS = [
    "candidate_id",
    "virus_name",
    "database_current_species",
    "virus_names",
    "virus_abbreviations",
    "historical_species_names",
    "abolished_species_names",
    "host_normalized_name",
    "host_mention",
    "tissue_canonical_name",
    "tissue_mention",
    "evidence_context",
]

OUTPUT_COLUMNS = [
    "input_row",
    "adjudicator_model_id",
    "adjudicator_model_revision",
    "adjudication_method",
    "single_agent_raw_output",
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


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def clean(value):
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return re.sub(r"\s+", " ", str(value)).strip()


def extract_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")

    if start < 0:
        raise ValueError("No JSON object found")

    parsed, _ = json.JSONDecoder().raw_decode(text[start:])

    if not isinstance(parsed, dict):
        raise ValueError("Output is not a JSON object")

    return parsed


def validate(parsed, context, labels, cfg):
    issues = []

    label_fields = {
        "final_relation_status": "relation_status",
        "joint_binding": "entity_binding",
        "anatomical_specificity": "anatomical_specificity",
        "infection_context": "infection_context",
        "resolution_status": "resolution_status",
    }

    for field, label_group in label_fields.items():
        if parsed.get(field) not in labels[label_group]:
            issues.append(f"invalid_{field}")

    bool_fields = [
        "virus_match",
        "host_match",
        "tissue_match",
        "include_anatomical_relation",
        "requires_manual_review",
    ]

    for field in bool_fields:
        if type(parsed.get(field)) is not bool:
            issues.append(f"invalid_{field}")

    try:
        confidence = float(parsed.get("confidence"))

        if not (
            float(cfg.get("confidence_min", 0.0))
            <= confidence
            <= float(cfg.get("confidence_max", 1.0))
        ):
            issues.append("confidence_out_of_range")

    except (TypeError, ValueError):
        issues.append("invalid_confidence")

    quote = clean(parsed.get("evidence_quote"))

    if (
        quote
        and cfg.get("require_quote_in_context", True)
        and quote not in clean(context)
    ):
        issues.append("evidence_quote_not_in_context")

    if parsed.get("final_relation_status") in {"positive", "negative"}:
        if parsed.get("joint_binding") != "supported":
            issues.append("positive_without_joint_binding")

        for field in ("virus_match", "host_match", "tissue_match"):
            if parsed.get(field) is not True:
                issues.append(f"positive_without_{field}")

    if (
        parsed.get("anatomical_specificity") == "not_anatomical"
        and parsed.get("include_anatomical_relation") is True
    ):
        issues.append("non_anatomical_candidate_included")

    return issues


def load_model(cfg):
    model_dir = Path(cfg["local_model_dir"])

    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(
            f"Model configuration not found: {model_dir}"
        )

    dtype_map = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }

    dtype_name = cfg.get("torch_dtype", "bfloat16")

    if dtype_name not in dtype_map:
        raise ValueError(f"Unsupported torch_dtype: {dtype_name}")

    processor = AutoProcessor.from_pretrained(
        model_dir,
        revision=cfg.get("revision"),
        local_files_only=cfg.get("local_files_only", True),
    )

    model = AutoModelForMultimodalLM.from_pretrained(
        model_dir,
        revision=cfg.get("revision"),
        local_files_only=cfg.get("local_files_only", True),
        device_map=cfg.get("device_map", "auto"),
        dtype=dtype_map[dtype_name],
    )

    model.eval()

    return processor, model


def predict(processor, model, prompt, cfg):
    messages = [{
        "role": "user",
        "content": [{"type": "text", "text": prompt}],
    }]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=cfg.get("enable_thinking", False),
        return_dict=True,
        return_tensors="pt",
    )

    input_length = inputs["input_ids"].shape[1]

    if input_length > int(cfg.get("max_input_tokens", 8192)):
        return "", {}, f"input_too_long:{input_length}"

    inputs = {
        key: value.to(model.device) if hasattr(value, "to") else value
        for key, value in inputs.items()
    }

    temperature = float(cfg.get("temperature", 0.0))

    generation_kwargs = {
        "max_new_tokens": int(cfg.get("max_new_tokens", 512)),
        "do_sample": temperature > 0,
        "repetition_penalty": float(
            cfg.get("repetition_penalty", 1.0)
        ),
    }

    if temperature > 0:
        generation_kwargs["temperature"] = temperature

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            **generation_kwargs,
        )

    if not isinstance(output, torch.Tensor):
        output = output.sequences

    raw = processor.decode(
        output[0][input_length:],
        skip_special_tokens=True,
    ).strip()

    try:
        return raw, extract_json(raw), ""
    except (ValueError, json.JSONDecodeError) as exc:
        return raw, {}, f"{type(exc).__name__}: {exc}"


def make_record(row, row_index, parsed, raw, parse_error, cfg):
    issues = (
        validate(
            parsed,
            row["evidence_context"],
            cfg["labels"],
            cfg["validation"],
        )
        if parsed
        else ["parse_failed"]
    )

    method = "single_llm_agent"

    if parsed.get("final_relation_status") == "positive":
        valid_binding = (
            parsed.get("virus_match") is True
            and parsed.get("host_match") is True
            and parsed.get("tissue_match") is True
            and parsed.get("joint_binding") == "supported"
        )

        if not valid_binding:
            parsed["final_relation_status"] = "uncertain"
            parsed["include_anatomical_relation"] = False
            parsed["requires_manual_review"] = True
            parsed["resolution_status"] = "manual_review"
            parsed["reason"] = (
                "Positive relation lacked complete virus, host, "
                "tissue and joint binding."
            )
            issues.append("positive_without_complete_binding")
            method = "single_agent_positive_overridden"

    resolution = parsed.get("resolution_status", "")

    if (
        issues
        or parsed.get("requires_manual_review") is True
        or resolution != "resolved"
    ):
        resolution = "manual_review"

    record = row.to_dict()

    record.update({
        "input_row": row_index,
        "adjudicator_model_id": cfg["model"]["model_id"],
        "adjudicator_model_revision": "local",
        "adjudication_method": method,
        "single_agent_raw_output": raw,
        "single_agent_parse_error": parse_error,
        "single_agent_validation_issues": "; ".join(
            dict.fromkeys(issues)
        ),
        "single_agent_output_valid": len(issues) == 0,
        "adjudicated_virus_match": parsed.get("virus_match"),
        "adjudicated_host_match": parsed.get("host_match"),
        "adjudicated_tissue_match": parsed.get("tissue_match"),
        "adjudicated_joint_binding": parsed.get(
            "joint_binding", ""
        ),
        "final_relation_status": parsed.get(
            "final_relation_status", ""
        ),
        "adjudicated_anatomical_specificity": parsed.get(
            "anatomical_specificity", ""
        ),
        "adjudicated_include_anatomical_relation": parsed.get(
            "include_anatomical_relation"
        ),
        "adjudicated_evidence_type": parsed.get(
            "evidence_type", ""
        ),
        "adjudicated_infection_context": parsed.get(
            "infection_context", ""
        ),
        "adjudicated_evidence_quote": parsed.get(
            "evidence_quote", ""
        ),
        "adjudicated_confidence": parsed.get("confidence"),
        "requires_manual_review": parsed.get(
            "requires_manual_review"
        ),
        "resolution_status": resolution,
        "adjudicator_reason": parsed.get("reason", ""),
    })

    return record


def load_completed(path, start, end, columns):
    completed = set()

    if not path.exists():
        return completed

    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        if reader.fieldnames != columns:
            raise ValueError(
                "Existing CSV columns do not match the current script."
            )

        for record in reader:
            row_index = int(record["input_row"])

            if (
                row_index < start
                or row_index >= end
                or row_index in completed
            ):
                raise ValueError(
                    f"Invalid existing input_row: {row_index}"
                )

            completed.add(row_index)

    return completed


def save_predictions(rows, output_path, columns):
    if not rows:
        return

    with output_path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=columns,
            extrasaction="ignore",
        )

        if f.tell() == 0:
            writer.writeheader()

        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())

    rows.clear()


def main():
    parser = argparse.ArgumentParser(
        description="Adjudicate disputed virus-host-tissue relations."
    )
    parser.add_argument(
        "--config",
        default="config/disagreement_agent.yml",
    )
    parser.add_argument("--chunk-index", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--test", action="store_true")

    args = parser.parse_args()
    cfg = load_yaml(args.config)

    model_cfg = cfg["model"]
    runtime_cfg = cfg.get("runtime", {})
    output_cfg = cfg["output"]

    chunk_index = args.chunk_index
    chunk_size = (
        args.chunk_size
        if args.chunk_size is not None
        else int(runtime_cfg.get("chunk_size", 1000))
    )
    save_every = int(runtime_cfg.get("save_every", 10))
    resume = args.resume or bool(runtime_cfg.get("resume", False))

    if chunk_index < 0 or chunk_size < 1 or save_every < 1:
        parser.error("Invalid chunk or save settings")

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    input_path = Path(output_cfg["disagreement_file"])
    model_id = model_cfg["model_id"]
    model_dir = Path(model_cfg["local_model_dir"])
    prompt_path = Path(cfg["agent"]["prompt_file"])
    output_dir = Path(output_cfg["chunks_dir"])

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(model_dir)

    if not prompt_path.is_file():
        raise FileNotFoundError(prompt_path)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    source = pd.read_csv(
        input_path,
        dtype={"candidate_id": str, "pmid": str},
        keep_default_na=False,
        low_memory=False,
    )

    missing = set(REQUIRED_COLUMNS) - set(source.columns)

    if missing:
        raise ValueError(
            f"Missing input columns: {sorted(missing)}"
        )

    if set(source.columns) & set(OUTPUT_COLUMNS):
        raise ValueError("Input contains reserved output columns")

    start = chunk_index * chunk_size
    end = min(start + chunk_size, len(source))

    if start >= len(source):
        raise ValueError("Chunk index outside input dataset")

    output_dir.mkdir(parents=True, exist_ok=True)

    suffix = "_test" if args.test else ""
    prefix = output_cfg.get(
        "chunk_prefix", "adjudicated_gemma4"
    )

    output_path = output_dir / (
        f"{prefix}_chunk{chunk_index:04d}{suffix}.csv"
    )
    manifest_path = output_path.with_suffix(".json")

    manifest = {
        "input": str(input_path.resolve()),
        "size": input_path.stat().st_size,
        "mtime_ns": input_path.stat().st_mtime_ns,
        "model_id": model_id,
        "chunk_index": chunk_index,
        "chunk_size": chunk_size,
        "start": start,
        "end": end,
        "max_new_tokens": int(
            model_cfg.get("max_new_tokens", 512)
        ),
        "max_input_tokens": int(
            model_cfg.get("max_input_tokens", 8192)
        ),
    }

    if manifest_path.exists():
        previous = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        if previous != manifest:
            raise ValueError(
                "Manifest settings or input changed"
            )

    elif output_path.exists():
        raise ValueError(
            "Existing output has no manifest"
        )

    if output_path.exists() and not resume:
        raise FileExistsError(output_path)

    columns = list(source.columns) + OUTPUT_COLUMNS
    completed = load_completed(
        output_path,
        start,
        end,
        columns,
    )

    prompt_template = prompt_path.read_text(
        encoding="utf-8"
    )

    processor, model = load_model(model_cfg)

    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    pending = []
    processed = 0

    try:
        for row_index in range(start, end):
            if row_index in completed:
                continue

            if args.limit is not None and processed >= args.limit:
                break

            row = source.iloc[row_index]

            fields = {
                field: clean(row.get(field))
                for field in REQUIRED_COLUMNS
                if field != "candidate_id"
            }

            prompt = prompt_template.format(**fields)

            raw, parsed, error = predict(
                processor,
                model,
                prompt,
                model_cfg,
            )

            record = make_record(
                row,
                row_index,
                parsed,
                raw,
                error,
                cfg,
            )

            pending.append(record)
            processed += 1

            if len(pending) >= save_every:
                save_predictions(
                    pending,
                    output_path,
                    columns,
                )

    finally:
        save_predictions(
            pending,
            output_path,
            columns,
        )


if __name__ == "__main__":
    main()
