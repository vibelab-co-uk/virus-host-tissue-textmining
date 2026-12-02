
import argparse
import hashlib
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


def normalize_key(value):
    text = normalize_space(value).lower()
    text = text.replace("‐", "-").replace("‑", "-").replace("–", "-")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text):
    text = normalize_space(text)

    if not text:
        return []

    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
        if sentence.strip()
    ]


def require_columns(df, columns, label):
    missing = [
        col for col in columns
        if col and col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{label} is missing required columns: {missing}. "
            f"Available columns: {list(df.columns)}"
        )


def read_csv(path, pmid_col="pmid"):
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_csv(
        path,
        dtype={pmid_col: str},
        low_memory=False,
    )

    df.columns = df.columns.str.strip()

    if pmid_col in df.columns:
        df[pmid_col] = df[pmid_col].astype(str).str.strip()

    return df


def locate_sentence_index(sentence, article_sentences):
    target = normalize_key(sentence)

    if not target:
        return None

    for i, candidate in enumerate(article_sentences):
        if normalize_key(candidate) == target:
            return i

    for i, candidate in enumerate(article_sentences):
        candidate_key = normalize_key(candidate)

        if target in candidate_key or candidate_key in target:
            return i

    return None


def safe_int(value):
    if value is None or not normalize_space(value):
        return None

    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def candidate_id(parts):
    text = "||".join(normalize_key(part) for part in parts)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:20]


def make_context(sentences, indices, window):
    valid_indices = [i for i in indices if i is not None]

    if not valid_indices:
        return " ".join(sentences)

    start = max(0, min(valid_indices) - window)
    end = min(len(sentences), max(valid_indices) + window + 1)

    return " ".join(sentences[start:end])


def row_value(row, column):
    return normalize_space(row.get(column)) if column else ""


def prepare_mentions(mentions, columns, sentences):
    records = []
    index_col = columns.get("sentence_index")
    sentence_col = columns.get("sentence")

    for _, row in mentions.iterrows():
        index = safe_int(row.get(index_col)) if index_col else None

        if index is None:
            index = locate_sentence_index(
                row_value(row, sentence_col),
                sentences,
            )

        records.append((row, index))

    return records


def build_candidate_pairs(host_records, tissue_records, adjacent_window, allow_fallback):
    pairs = []

    for host_row, host_idx in host_records:
        for tissue_row, tissue_idx in tissue_records:
            distance = (
                abs(host_idx - tissue_idx)
                if host_idx is not None and tissue_idx is not None
                else None
            )

            if distance is not None and distance <= adjacent_window:
                scope = (
                    "same_sentence"
                    if distance == 0
                    else "adjacent_sentence"
                )

                pairs.append((
                    host_row,
                    host_idx,
                    tissue_row,
                    tissue_idx,
                    scope,
                    distance,
                ))

    if not pairs and allow_fallback:
        for host_row, host_idx in host_records:
            for tissue_row, tissue_idx in tissue_records:
                distance = (
                    abs(host_idx - tissue_idx)
                    if host_idx is not None and tissue_idx is not None
                    else None
                )

                pairs.append((
                    host_row,
                    host_idx,
                    tissue_row,
                    tissue_idx,
                    "article_level_fallback",
                    distance,
                ))

    return pairs


def main():
    parser = argparse.ArgumentParser(
        description="Build candidate virus-host-tissue relations."
    )
    parser.add_argument(
        "--config",
        default="config/relation_extraction.yml",
    )

    args = parser.parse_args()
    cfg = load_yaml(args.config)

    input_cfg = cfg["input"]
    column_cfg = cfg["columns"]

    join_keys = cfg.get(
        "join_keys",
        ["group_key", "virus_folder", "pmid"],
    )

    article_cols = column_cfg["article"]
    host_cols = column_cfg["host"]
    tissue_cols = column_cfg["tissue"]

    articles = read_csv(Path(input_cfg["articles_file"]))
    hosts = read_csv(Path(input_cfg["host_mentions_file"]))
    tissues = read_csv(Path(input_cfg["tissue_mentions_file"]))

    require_columns(
        articles,
        join_keys + [
            article_cols.get("title"),
            article_cols.get("abstract"),
            article_cols.get("virus_name"),
        ],
        "Article file",
    )

    require_columns(
        hosts,
        join_keys + [
            host_cols.get("mention"),
            host_cols.get("normalized_name"),
            host_cols.get("sentence"),
        ],
        "Host mention file",
    )

    require_columns(
        tissues,
        join_keys + [
            tissue_cols.get("mention"),
            tissue_cols.get("sentence"),
        ],
        "Tissue mention file",
    )

    candidate_cfg = cfg.get("candidate_generation", {})

    adjacent_window = int(
        candidate_cfg.get("adjacent_sentence_window", 1)
    )
    context_window = int(
        candidate_cfg.get("context_sentence_window", 1)
    )
    allow_fallback = bool(
        candidate_cfg.get("allow_article_level_fallback", True)
    )
    include_unresolved = bool(
        candidate_cfg.get("include_unresolved_hosts", False)
    )
    max_per_article = int(
        candidate_cfg.get("max_candidates_per_article", 200)
    )

    status_col = host_cols.get("classification_status")

    if (
        status_col
        and status_col in hosts.columns
        and not include_unresolved
    ):
        hosts = hosts.loc[
            hosts[status_col] == "classified"
        ].copy()

    host_groups = {
        key: group
        for key, group in hosts.groupby(
            join_keys,
            dropna=False,
            sort=False,
        )
    }

    tissue_groups = {
        key: group
        for key, group in tissues.groupby(
            join_keys,
            dropna=False,
            sort=False,
        )
    }

    output_rows = []

    article_groups = articles.groupby(
        join_keys,
        dropna=False,
        sort=False,
    )

    for key, article_group in article_groups:
        key_tuple = key if isinstance(key, tuple) else (key,)

        if key_tuple not in host_groups or key_tuple not in tissue_groups:
            continue

        article = article_group.iloc[0]

        title = row_value(article, article_cols.get("title"))
        abstract = row_value(article, article_cols.get("abstract"))
        virus_name = row_value(article, article_cols.get("virus_name"))

        full_text = ". ".join(
            text for text in (title, abstract) if text
        )
        sentences = split_sentences(full_text)

        host_records = prepare_mentions(
            host_groups[key_tuple],
            host_cols,
            sentences,
        )

        tissue_records = prepare_mentions(
            tissue_groups[key_tuple],
            tissue_cols,
            sentences,
        )

        pairs = build_candidate_pairs(
            host_records,
            tissue_records,
            adjacent_window,
            allow_fallback,
        )

        seen = set()
        article_count = 0

        for host_row, host_idx, tissue_row, tissue_idx, scope, distance in pairs:
            host_name = (
                row_value(host_row, host_cols.get("normalized_name"))
                or row_value(host_row, host_cols.get("mention"))
            )

            tissue_name = (
                row_value(tissue_row, tissue_cols.get("canonical_name"))
                or row_value(tissue_row, tissue_cols.get("mention"))
            )

            tissue_uberon_id = row_value(
                tissue_row,
                tissue_cols.get("uberon_id"),
            )

            dedupe_key = (
                normalize_key(host_name),
                normalize_key(tissue_name),
                tissue_uberon_id,
                host_idx,
                tissue_idx,
            )

            if dedupe_key in seen:
                continue

            seen.add(dedupe_key)

            evidence_context = make_context(
                sentences,
                [host_idx, tissue_idx],
                context_window,
            )

            cid = candidate_id(
                list(key_tuple) + [
                    virus_name,
                    host_name,
                    tissue_name,
                    host_idx,
                    tissue_idx,
                ]
            )

            candidate = {
                **dict(zip(join_keys, key_tuple)),
                "candidate_id": cid,
                "virus_name": virus_name,
                "title": title,
                "abstract": abstract,
                "host_mention": row_value(
                    host_row, host_cols.get("mention")
                ),
                "host_normalized_name": host_name,
                "host_taxid": row_value(
                    host_row, host_cols.get("taxid")
                ),
                "host_rank": row_value(
                    host_row, host_cols.get("rank")
                ),
                "host_confidence": row_value(
                    host_row, host_cols.get("confidence")
                ),
                "host_sentence": row_value(
                    host_row, host_cols.get("sentence")
                ),
                "host_sentence_index": host_idx,
                "tissue_mention": row_value(
                    tissue_row, tissue_cols.get("mention")
                ),
                "tissue_canonical_name": tissue_name,
                "tissue_umls_id": row_value(
                    tissue_row, tissue_cols.get("umls_id")
                ),
                "tissue_uberon_id": tissue_uberon_id,
                "anatomical_system": row_value(
                    tissue_row, tissue_cols.get("anatomical_system")
                ),
                "tissue_sentence": row_value(
                    tissue_row, tissue_cols.get("sentence")
                ),
                "tissue_sentence_index": tissue_idx,
                "candidate_scope": scope,
                "sentence_distance": distance,
                "evidence_context": evidence_context,
            }

            output_rows.append(candidate)
            article_count += 1

            if article_count >= max_per_article:
                break

    output_file = Path(cfg["output"]["candidate_file"])
    output_file.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(output_rows).to_csv(
        output_file,
        index=False,
    )


if __name__ == "__main__":
    main()
