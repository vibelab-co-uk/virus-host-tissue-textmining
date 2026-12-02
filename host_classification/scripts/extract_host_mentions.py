
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import yaml
from tqdm import tqdm


TAXON_COLUMNS = [
    "normalized_name",
    "taxid",
    "rank",
    "kingdom",
    "phylum",
    "class",
    "order",
    "family",
    "genus",
    "species",
    "host_group",
]

SUMMARY_COLUMNS = [
    "n_hosts",
    "hosts",
    "host_taxids",
    "host_ranks",
    "host_groups",
    "host_confidence_scores",
    "host_confidence_labels",
    "host_all_confidence_labels",
    "host_aliases_detected",
    "host_extractors",
    "host_mention_counts",
    "host_evidence_sentences",
    "unresolved_candidates",
    "unresolved_evidence_sentences",
    "n_unresolved_candidates",
    "needs_manual_review",
]


def read_yaml(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def normalize_space(value):
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return re.sub(
        r"\s+",
        " ",
        str(value).replace("\n", " ").replace("\r", " "),
    ).strip()


def normalize_key(value):
    text = normalize_space(value).lower()
    text = re.sub(r"[‐‑–]", "-", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text):
    text = normalize_space(text)

    if not text:
        return []

    return [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
        if part.strip()
    ]


def compile_context_patterns(terms, case_sensitive=False):
    terms = {
        normalize_space(term)
        for term in terms
        if normalize_space(term)
    }

    if not terms:
        return re.compile(r"a^")

    pattern = (
        r"(?<![A-Za-z])("
        + "|".join(re.escape(term) for term in sorted(terms, key=len, reverse=True))
        + r")(?![A-Za-z])"
    )

    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(pattern, flags)


def find_pattern_terms(pattern, text):
    return sorted({match.group(0) for match in pattern.finditer(text)})


def build_manual_term_patterns(cfg):
    manual_cfg = cfg.get("manual_matching", {})
    terms_by_key = manual_cfg.get("terms", {})
    flags = 0 if manual_cfg.get("case_sensitive", False) else re.IGNORECASE

    patterns = []

    for group_key, terms in terms_by_key.items():
        for term in terms or []:
            term = normalize_space(term)

            if not term:
                continue

            pattern = re.compile(
                rf"(?<![A-Za-z]){re.escape(term)}(?![A-Za-z])",
                flags,
            )

            patterns.append((group_key, term, pattern))

    return sorted(patterns, key=lambda item: len(item[1]), reverse=True)


def manual_match_sentence(sentence, patterns, longest_only=True):
    matches = []
    occupied = []

    for group_key, _, pattern in patterns:
        for match in pattern.finditer(sentence):
            start, end = match.span()

            if longest_only and any(
                start < previous_end and end > previous_start
                for previous_start, previous_end in occupied
            ):
                continue

            matches.append({
                "matched_text": match.group(0),
                "matched_key_hint": group_key,
                "start_char": start,
                "end_char": end,
                "extractor": "manual_yaml",
                "ner_label": "manual_host_term",
                "ner_score": None,
                "linked_taxon_id": None,
                "linked_taxon_name": None,
                "linked_taxon_score": None,
                "linked_taxon_source": None,
                "raw_entity": None,
            })

            occupied.append((start, end))

    return matches


def init_taxonerd(cfg):
    tx_cfg = cfg.get("taxonerd", {})

    if not tx_cfg.get("enabled", True):
        return None

    fail_on_error = bool(tx_cfg.get("fail_on_error", True))
    model_name = normalize_space(tx_cfg.get("model", "en_ner_eco_md"))
    prefer_gpu = bool(tx_cfg.get("prefer_gpu", False))

    exclude = tx_cfg.get("exclude", [
        "tagger",
        "attribute_ruler",
        "lemmatizer",
        "parser",
        "pysbd_sentencizer",
        "taxo_abbrev_detector",
        "taxon_linker",
    ])

    if exclude is None:
        exclude = []

    try:
        from taxonerd import TaxoNERD
        import spacy

        if not spacy.util.is_package(model_name):
            raise RuntimeError(
                f"TaxoNERD model '{model_name}' is not installed."
            )

        taxonerd = TaxoNERD(prefer_gpu=prefer_gpu)
        nlp = taxonerd.load(model=model_name, exclude=list(exclude))

        if "ner" not in nlp.pipe_names:
            raise RuntimeError(
                f"Model '{model_name}' has no NER component."
            )

        test_text = normalize_space(
            tx_cfg.get("smoke_test_text", "Brown bears and Ursus arctos.")
        )

        if test_text:
            nlp(test_text)

        return nlp

    except Exception as exc:
        if fail_on_error:
            raise RuntimeError(
                f"TaxoNERD initialisation failed: {exc}"
            ) from exc

        print(f"Warning: TaxoNERD unavailable: {exc}")
        return None


def extract_taxonerd_entities(nlp, sentence, min_chars=3):
    if nlp is None or not sentence:
        return []

    try:
        doc = nlp(sentence)
    except Exception as exc:
        print(f"Warning: TaxoNERD sentence extraction failed: {exc}")
        return []

    entities = []

    for entity in doc.ents:
        matched_text = normalize_space(entity.text)

        if len(matched_text) < min_chars:
            continue

        entities.append({
            "matched_text": matched_text,
            "matched_key_hint": None,
            "start_char": int(entity.start_char),
            "end_char": int(entity.end_char),
            "extractor": "taxonerd",
            "ner_label": entity.label_ or "taxon",
            "ner_score": None,
            "linked_taxon_id": None,
            "linked_taxon_name": None,
            "linked_taxon_score": None,
            "linked_taxon_source": None,
            "raw_entity": repr(entity),
        })

    return entities


def parse_dmp_line(line):
    line = line.rstrip("\n")

    if line.endswith("\t|"):
        line = line[:-2]

    return [part.strip() for part in line.split("\t|\t")]


def load_ncbi_names(names_path):
    name_to_taxids = {}
    taxid_to_name = {}

    allowed_classes = {
        "scientific name",
        "synonym",
        "common name",
        "genbank common name",
        "equivalent name",
        "blast name",
    }

    with names_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = parse_dmp_line(line)

            if len(parts) < 4:
                continue

            try:
                taxid = int(parts[0])
            except ValueError:
                continue

            name = parts[1]
            name_class = parts[3].lower()

            if name_class == "scientific name":
                taxid_to_name[taxid] = name

            if name_class not in allowed_classes:
                continue

            key = normalize_key(name)

            if key:
                name_to_taxids.setdefault(key, []).append(taxid)

    return name_to_taxids, taxid_to_name


def load_ncbi_nodes(nodes_path):
    parent_by_taxid = {}
    rank_by_taxid = {}

    with nodes_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = parse_dmp_line(line)

            if len(parts) < 3:
                continue

            try:
                taxid = int(parts[0])
                parent_taxid = int(parts[1])
            except ValueError:
                continue

            parent_by_taxid[taxid] = parent_taxid
            rank_by_taxid[taxid] = parts[2]

    return parent_by_taxid, rank_by_taxid


def init_ncbi_taxdump(cfg):
    tax_cfg = cfg.get("taxonomy", {})

    if not tax_cfg.get("enabled", False):
        return None

    if tax_cfg.get("backend") != "ncbi_taxdump":
        raise ValueError("taxonomy.backend must be 'ncbi_taxdump'")

    taxdump_dir = Path(tax_cfg.get("taxdump_dir", "data/host_tax"))
    names_path = taxdump_dir / "names.dmp"
    nodes_path = taxdump_dir / "nodes.dmp"

    for path in (names_path, nodes_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing NCBI taxonomy file: {path}")

    name_to_taxids, taxid_to_name = load_ncbi_names(names_path)
    parent_by_taxid, rank_by_taxid = load_ncbi_nodes(nodes_path)

    return {
        "name_to_taxids": name_to_taxids,
        "taxid_to_name": taxid_to_name,
        "parent_by_taxid": parent_by_taxid,
        "rank_by_taxid": rank_by_taxid,
    }


def lookup_taxids_for_name(name, ncbi):
    query = normalize_space(name)

    if not query:
        return []

    candidates = [query]
    query_lower = query.lower()

    if query_lower.endswith("ies") and len(query) > 4:
        candidates.append(query[:-3] + "y")

    if query_lower.endswith("s") and len(query) > 4:
        candidates.append(query[:-1])

    prefixes = [
        "wild ",
        "domestic ",
        "common ",
        "black ",
        "brown ",
        "fruit ",
        "bottlenose ",
        "siberian ",
        "ringed ",
        "harp ",
        "pacific ",
        "chum ",
        "pink ",
    ]

    for prefix in prefixes:
        if query_lower.startswith(prefix):
            candidates.append(query[len(prefix):])

    phrase_map = {
        "humans": "Homo sapiens",
        "human": "Homo sapiens",
        "patients": "Homo sapiens",
        "patient": "Homo sapiens",
        "children": "Homo sapiens",
        "child": "Homo sapiens",
        "fruit bats": "Chiroptera",
        "fruit bat": "Chiroptera",
        "flying foxes": "Pteropus",
        "flying fox": "Pteropus",
        "birds": "Aves",
        "bird": "Aves",
        "avian": "Aves",
        "poultry": "Galliformes",
        "domestic poultry": "Galliformes",
        "pigs": "Sus scrofa",
        "pig": "Sus scrofa",
        "swine": "Sus scrofa",
        "horses": "Equus caballus",
        "horse": "Equus caballus",
        "black rats": "Rattus rattus",
        "rats": "Rattus",
        "rat": "Rattus",
        "mice": "Mus",
        "mouse": "Mus musculus",
        "seals": "Phocidae",
        "seal": "Phocidae",
        "common seals": "Phoca vitulina",
        "ringed seals": "Phoca hispida",
        "harp seals": "Pagophilus groenlandicus",
        "porpoises": "Phocoenidae",
        "porpoise": "Phocoenidae",
        "dolphins": "Delphinidae",
        "dolphin": "Delphinidae",
        "bottlenose dolphins": "Tursiops truncatus",
        "fish": "Actinopteri",
        "fishes": "Actinopteri",
        "salmon": "Salmonidae",
        "trout": "Salmonidae",
        "chum salmon": "Oncorhynchus keta",
        "pink salmon": "Oncorhynchus gorbuscha",
        "pacific salmon": "Oncorhynchus",
    }

    key = normalize_key(query)

    if key in phrase_map:
        candidates.insert(0, phrase_map[key])

    taxids = []
    seen = set()

    for candidate in candidates:
        for taxid in ncbi["name_to_taxids"].get(
            normalize_key(candidate), []
        ):
            if taxid not in seen:
                seen.add(taxid)
                taxids.append(taxid)

    return taxids


def get_lineage_taxids(taxid, ncbi, max_steps=200):
    lineage = [taxid]
    current = taxid

    for _ in range(max_steps):
        parent = ncbi["parent_by_taxid"].get(current)

        if parent is None or parent == current:
            break

        lineage.append(parent)
        current = parent

    return lineage[::-1]


def lineage_to_rows(lineage_taxids, ncbi):
    return [
        {
            "taxid": taxid,
            "name": ncbi["taxid_to_name"].get(taxid),
            "rank": ncbi["rank_by_taxid"].get(taxid),
        }
        for taxid in lineage_taxids
    ]


def rank_value(lineage_rows, rank):
    for row in lineage_rows:
        if row["rank"] == rank:
            return row["name"]

    return None


def choose_best_taxid(taxids, ncbi, cfg):
    if not taxids:
        return None

    tax_cfg = cfg.get("taxonomy", {})
    keep = set(tax_cfg.get("keep_lineages", []) or [])
    exclude = set(tax_cfg.get("exclude_lineages", []) or [])

    rank_scores = {
        "species": 12,
        "subspecies": 11,
        "genus": 10,
        "family": 8,
        "order": 7,
        "class": 6,
        "phylum": 4,
        "kingdom": 3,
        "superkingdom": 2,
        "domain": 2,
    }

    scored = []

    for taxid in taxids:
        lineage = lineage_to_rows(
            get_lineage_taxids(taxid, ncbi), ncbi
        )
        lineage_names = {
            row["name"] for row in lineage if row["name"]
        }

        rank = ncbi["rank_by_taxid"].get(taxid)
        score = rank_scores.get(rank, 0)

        if keep.intersection(lineage_names):
            score += 100

        if exclude.intersection(lineage_names):
            score -= 100

        scored.append((score, taxid))

    return max(scored)[1]


def empty_classification(status, taxonomy_status):
    return {
        **dict.fromkeys(TAXON_COLUMNS),
        "classification_status": status,
        "taxonomy_status": taxonomy_status,
        "lineage_names": None,
        "lineage_ranks": None,
    }


def classify_mention_ncbi_taxdump(
    matched_text,
    matched_key_hint,
    ncbi,
    cfg,
):
    if ncbi is None:
        return empty_classification("unmatched", "taxonomy_disabled")

    taxids = lookup_taxids_for_name(matched_text, ncbi)

    if not taxids and matched_key_hint:
        taxids = lookup_taxids_for_name(matched_key_hint, ncbi)

    best_taxid = choose_best_taxid(taxids, ncbi, cfg)

    if best_taxid is None:
        return empty_classification(
            "unmatched",
            "unresolved_ncbi_taxdump",
        )

    lineage = lineage_to_rows(
        get_lineage_taxids(best_taxid, ncbi), ncbi
    )

    lineage_names = [
        row["name"] for row in lineage if row["name"]
    ]
    lineage_name_set = set(lineage_names)

    lineage_ranks = [
        f"{row['rank']}:{row['name']}"
        for row in lineage
        if row["name"]
    ]

    tax_cfg = cfg.get("taxonomy", {})
    keep = set(tax_cfg.get("keep_lineages", []) or [])
    exclude = set(tax_cfg.get("exclude_lineages", []) or [])

    rank = ncbi["rank_by_taxid"].get(best_taxid)
    name = ncbi["taxid_to_name"].get(best_taxid)

    classification = {
        "normalized_name": name,
        "taxid": best_taxid,
        "rank": rank,
        "kingdom": rank_value(lineage, "kingdom"),
        "phylum": rank_value(lineage, "phylum"),
        "class": rank_value(lineage, "class"),
        "order": rank_value(lineage, "order"),
        "family": rank_value(lineage, "family"),
        "genus": rank_value(lineage, "genus"),
        "species": (
            name if rank == "species"
            else rank_value(lineage, "species")
        ),
        "host_group": (
            rank_value(lineage, "class")
            or rank_value(lineage, "phylum")
        ),
    }

    if exclude.intersection(lineage_name_set):
        status = "excluded_taxonomy"
        taxonomy_status = "excluded_lineage"

    elif keep and not keep.intersection(lineage_name_set):
        status = "excluded_taxonomy"
        taxonomy_status = "not_host_lineage"

    else:
        status = "classified"
        taxonomy_status = "kept_host_lineage"

    return {
        **classification,
        "classification_status": status,
        "taxonomy_status": taxonomy_status,
        "lineage_names": "; ".join(lineage_names),
        "lineage_ranks": "; ".join(lineage_ranks),
    }


def build_taxonomy_lookup(cfg):
    tax_map = cfg.get("classification", {}).get("taxonomy_map", {})
    lookup = {}

    for map_key, entry in tax_map.items():
        entry = dict(entry or {})
        entry.setdefault("map_key", map_key)

        aliases = (
            list(entry.get("aliases", []) or [])
            + [map_key, entry.get("normalized_name", "")]
        )

        for alias in aliases:
            key = normalize_key(alias)

            if key:
                lookup[key] = entry

    return lookup


def classify_mention_manual_map(matched_text, matched_key_hint, lookup):
    for candidate in (matched_text, matched_key_hint):
        if not candidate:
            continue

        key = normalize_key(candidate)

        if key in lookup:
            entry = lookup[key]

            return {
                **{col: entry.get(col) for col in TAXON_COLUMNS},
                "classification_status": "classified",
                "taxonomy_status": "manual_yaml_map",
                "lineage_names": None,
                "lineage_ranks": None,
            }

    return empty_classification(
        "unmatched",
        "unmatched_manual_yaml_map",
    )


def deduplicate_mentions(mentions):
    seen = set()
    deduplicated = []

    for mention in mentions:
        key = (
            normalize_key(mention.get("matched_text")),
            mention.get("start_char"),
            mention.get("end_char"),
            mention.get("extractor"),
        )

        if key not in seen:
            seen.add(key)
            deduplicated.append(mention)

    return deduplicated


def confidence_from_context(high, low, negative, review, status):
    if status == "excluded_taxonomy":
        return "excluded_nonhost_taxonomy"

    if negative:
        return "review_negative_context"

    if review:
        return "review_lab_or_experimental_context"

    if high and status == "classified":
        return "high"

    if high:
        return "medium_unclassified_taxonerd"

    if low and status == "classified":
        return "medium"

    if status == "classified":
        return "low_no_host_context"

    return "review_unmatched_no_context"


def confidence_score(confidence, rank=None):
    scores = {
        "high": 0.95,
        "medium": 0.75,
        "low_no_host_context": 0.50,
        "medium_unclassified_taxonerd": 0.35,
        "review_lab_or_experimental_context": 0.30,
        "review_negative_context": 0.20,
        "review_unmatched_no_context": 0.15,
        "excluded_nonhost_taxonomy": 0.00,
    }

    rank_adjustments = {
        "species": 0.05,
        "subspecies": 0.04,
        "genus": 0.03,
    }

    score = (
        scores.get(normalize_space(confidence), 0.10)
        + rank_adjustments.get(rank, 0)
    )

    return round(min(score, 1.0), 2)


def unique_join(values, sep="; "):
    seen = set()
    result = []

    for value in values:
        cleaned = normalize_space(value)

        if not cleaned:
            continue

        key = cleaned.lower()

        if key not in seen:
            seen.add(key)
            result.append(cleaned)

    return sep.join(result)


def make_pmid_host_summary(articles, mentions_all, id_col, group_cols, text_cols):
    output = articles.copy()
    output["_original_row_order"] = range(len(output))

    summary_rows = []

    for article_id in output[id_col].drop_duplicates():
        article_mentions = mentions_all.loc[
            mentions_all[id_col] == article_id
        ].copy()

        classified = article_mentions.loc[
            article_mentions["classification_status"] == "classified"
        ].copy()

        unresolved = article_mentions.loc[
            article_mentions["classification_status"] == "unmatched"
        ].copy()

        host_entries = []

        if not classified.empty:
            classified["_host_group_key"] = classified.apply(
                lambda row: (
                    f"taxid:{normalize_space(row.get('taxid'))}"
                    if normalize_space(row.get("taxid"))
                    else f"name:{normalize_key(row.get('normalized_name'))}"
                ),
                axis=1,
            )

            for _, host_rows in classified.groupby(
                "_host_group_key",
                dropna=False,
            ):
                names = host_rows["normalized_name"].dropna()

                name = (
                    normalize_space(names.iloc[0])
                    if not names.empty
                    else ""
                )

                if not name:
                    continue

                scored = host_rows.copy()

                scored["confidence_score"] = scored.apply(
                    lambda row: confidence_score(
                        normalize_space(row.get("confidence")),
                        normalize_space(row.get("rank")) or None,
                    ),
                    axis=1,
                )

                best = scored.loc[
                    scored["confidence_score"].idxmax()
                ]

                host_entries.append({
                    "name": name,
                    "taxid": normalize_space(best.get("taxid")),
                    "rank": normalize_space(best.get("rank")),
                    "host_group": normalize_space(best.get("host_group")),
                    "score": float(best["confidence_score"]),
                    "best_confidence": normalize_space(
                        best.get("confidence")
                    ),
                    "all_confidence_labels": unique_join(
                        scored["confidence"]
                    ),
                    "aliases": unique_join(scored["matched_text"]),
                    "evidence": unique_join(scored["sentence"]),
                    "extractors": unique_join(scored["extractor"]),
                    "n_mentions": len(scored),
                })

        host_entries.sort(
            key=lambda entry: (-entry["score"], entry["name"].lower())
        )

        unresolved_candidates = unique_join(
            unresolved.get("matched_text", pd.Series(dtype=str))
        )
        unresolved_evidence = unique_join(
            unresolved.get("sentence", pd.Series(dtype=str))
        )

        summary_rows.append({
            id_col: article_id,
            "n_hosts": len(host_entries),
            "hosts": "; ".join(e["name"] for e in host_entries),
            "host_taxids": "; ".join(
                f"{e['name']}={e['taxid']}" for e in host_entries
            ),
            "host_ranks": "; ".join(
                f"{e['name']}={e['rank']}" for e in host_entries
            ),
            "host_groups": "; ".join(
                f"{e['name']}={e['host_group']}" for e in host_entries
            ),
            "host_confidence_scores": "; ".join(
                f"{e['name']}={e['score']:.2f}" for e in host_entries
            ),
            "host_confidence_labels": "; ".join(
                f"{e['name']}={e['best_confidence']}"
                for e in host_entries
            ),
            "host_all_confidence_labels": "; ".join(
                f"{e['name']}={e['all_confidence_labels']}"
                for e in host_entries
            ),
            "host_aliases_detected": "; ".join(
                f"{e['name']}: {e['aliases']}" for e in host_entries
            ),
            "host_extractors": "; ".join(
                f"{e['name']}={e['extractors']}" for e in host_entries
            ),
            "host_mention_counts": "; ".join(
                f"{e['name']}={e['n_mentions']}" for e in host_entries
            ),
            "host_evidence_sentences": " || ".join(
                f"{e['name']}: {e['evidence']}" for e in host_entries
            ),
            "unresolved_candidates": unresolved_candidates,
            "unresolved_evidence_sentences": unresolved_evidence,
            "n_unresolved_candidates": (
                unresolved["matched_text"]
                .dropna()
                .map(normalize_key)
                .nunique()
                if not unresolved.empty
                else 0
            ),
            "needs_manual_review": (
                not host_entries
                or not unresolved.empty
                or any(
                    e["best_confidence"].startswith("review")
                    or e["score"] < 0.50
                    for e in host_entries
                )
            ),
        })

    summary = pd.DataFrame(
        summary_rows,
        columns=[id_col, *SUMMARY_COLUMNS],
    )

    output = output.drop(
        columns=[c for c in SUMMARY_COLUMNS if c in output.columns]
    )

    output = output.merge(
        summary,
        on=id_col,
        how="left",
        sort=False,
        validate="many_to_one",
    )

    output = (
        output.sort_values("_original_row_order")
        .drop(columns="_original_row_order")
        .reset_index(drop=True)
    )

    output["n_hosts"] = output["n_hosts"].fillna(0).astype(int)
    output["n_unresolved_candidates"] = (
        output["n_unresolved_candidates"].fillna(0).astype(int)
    )
    output["needs_manual_review"] = (
        output["needs_manual_review"].fillna(True).astype(bool)
    )

    for col in SUMMARY_COLUMNS:
        if col not in {
            "n_hosts",
            "n_unresolved_candidates",
            "needs_manual_review",
        }:
            output[col] = output[col].fillna("")

    return output


def main():
    parser = argparse.ArgumentParser(
        description="Extract and classify host mentions from PubMed records."
    )
    parser.add_argument(
        "--config",
        default="config/host_classification.yml",
    )
    parser.add_argument("--input", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--test-taxonerd", action="store_true")

    args = parser.parse_args()
    cfg = read_yaml(args.config)

    if args.test_taxonerd:
        if init_taxonerd(cfg) is None:
            raise RuntimeError("TaxoNERD did not load.")
        return

    input_cfg = cfg.get("input", {})
    output_cfg = cfg.get("output", {})

    input_value = (
        args.input
        or input_cfg.get("csv_file")
        or input_cfg.get("csv")
    )

    output_value = (
        args.output_dir
        or output_cfg.get("output_dir")
        or output_cfg.get("directory")
    )

    if not input_value:
        raise KeyError("No input CSV specified in configuration.")

    if not output_value:
        raise KeyError("No output directory specified in configuration.")

    input_csv = Path(input_value)
    output_dir = Path(output_value)

    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    output_dir.mkdir(parents=True, exist_ok=True)

    articles = pd.read_csv(input_csv)

    id_col = input_cfg.get("id_column", "pmid")
    group_cols = input_cfg.get("group_columns", []) or []
    text_cols = input_cfg.get(
        "text_columns", ["title", "abstract"]
    ) or ["title", "abstract"]

    required = [id_col, *group_cols, *text_cols]
    missing = [col for col in required if col not in articles.columns]

    if missing:
        raise ValueError(f"Input CSV is missing columns: {missing}")

    manual_cfg = cfg.get("manual_matching", {})
    manual_patterns = (
        build_manual_term_patterns(cfg)
        if manual_cfg.get("enabled", True)
        else []
    )
    longest_only = bool(
        manual_cfg.get("longest_match_only", True)
    )

    context_cfg = cfg.get("context", {})
    context_patterns = {
        "high": compile_context_patterns(
            context_cfg.get("high_confidence_terms", [])
        ),
        "low": compile_context_patterns(
            context_cfg.get("lower_confidence_terms", [])
        ),
        "review": compile_context_patterns(
            context_cfg.get("review_context_terms", [])
        ),
        "negative": compile_context_patterns(
            context_cfg.get("negative_context_terms", [])
        ),
    }

    taxonomy_lookup = build_taxonomy_lookup(cfg)
    ncbi = init_ncbi_taxdump(cfg)
    nlp = init_taxonerd(cfg)

    taxonomy_enabled = cfg.get("taxonomy", {}).get("enabled", False)
    min_chars = int(cfg.get("taxonerd", {}).get("min_chars", 3))

    rows = []

    for _, article in tqdm(
        articles.iterrows(),
        total=len(articles),
        desc="Extracting host mentions",
    ):
        text = ". ".join(
            normalize_space(article[col])
            for col in text_cols
            if normalize_space(article[col])
        )

        for sentence_index, sentence in enumerate(split_sentences(text)):
            mentions = deduplicate_mentions(
                extract_taxonerd_entities(nlp, sentence, min_chars)
                + manual_match_sentence(
                    sentence,
                    manual_patterns,
                    longest_only,
                )
            )

            if not mentions:
                continue

            context = {
                key: find_pattern_terms(pattern, sentence)
                for key, pattern in context_patterns.items()
            }

            for mention in mentions:
                matched_text = mention["matched_text"]
                matched_key_hint = mention.get("matched_key_hint")

                if taxonomy_enabled:
                    classification = classify_mention_ncbi_taxdump(
                        matched_text,
                        matched_key_hint,
                        ncbi,
                        cfg,
                    )
                else:
                    classification = classify_mention_manual_map(
                        matched_text,
                        matched_key_hint,
                        taxonomy_lookup,
                    )

                confidence = confidence_from_context(
                    context["high"],
                    context["low"],
                    context["negative"],
                    context["review"],
                    classification["classification_status"],
                )

                row = {
                    id_col: article[id_col],
                    **{col: article[col] for col in group_cols},
                    "sentence_index": sentence_index,
                    "sentence": sentence,
                    **mention,
                    **classification,
                    "high_context_terms": "; ".join(context["high"]),
                    "lower_context_terms": "; ".join(context["low"]),
                    "review_context_terms": "; ".join(context["review"]),
                    "negative_context_terms": "; ".join(context["negative"]),
                    "confidence": confidence,
                    "manual_review": (
                        confidence.startswith("review")
                        or classification["classification_status"] == "unmatched"
                    ),
                }

                rows.append(row)

    mentions_all = pd.DataFrame(rows)

    paths = {
        "mentions": output_dir / output_cfg.get(
            "mentions_csv", "host_mentions_taxclassified.csv"
        ),
        "review": output_dir / output_cfg.get(
            "review_csv", "host_mentions_for_manual_review.csv"
        ),
        "unmatched": output_dir / output_cfg.get(
            "unmatched_csv", "host_mentions_unmatched_taxa.csv"
        ),
        "summary": output_dir / output_cfg.get(
            "summary_csv", "host_summary_by_virus.csv"
        ),
        "all_candidates": output_dir / output_cfg.get(
            "all_candidates_csv", "host_mentions_all_taxonerd_candidates.csv"
        ),
        "excluded": output_dir / output_cfg.get(
            "excluded_csv", "host_mentions_excluded_nonhost_taxa.csv"
        ),
        "pmid_summary": output_dir / output_cfg.get(
            "pmid_summary_csv", "host_summary_by_pmid.csv"
        ),
    }

    if mentions_all.empty:
        mentions_all = pd.DataFrame(
            columns=[
                id_col,
                *group_cols,
                "sentence_index",
                "sentence",
                "matched_text",
                "classification_status",
                "manual_review",
                *TAXON_COLUMNS,
            ]
        )

        for key in (
            "mentions",
            "review",
            "unmatched",
            "summary",
            "all_candidates",
            "excluded",
        ):
            mentions_all.to_csv(paths[key], index=False)

        pmid_summary = make_pmid_host_summary(
            articles,
            mentions_all,
            id_col,
            group_cols,
            text_cols,
        )
        pmid_summary.to_csv(paths["pmid_summary"], index=False)
        return

    sort_cols = [
        col
        for col in ("virus_folder", id_col, "sentence_index", "matched_text")
        if col in mentions_all.columns
    ]

    mentions_all = (
        mentions_all.sort_values(sort_cols)
        .reset_index(drop=True)
    )

    mentions_all.to_csv(paths["all_candidates"], index=False)

    excluded = mentions_all.loc[
        mentions_all["classification_status"] == "excluded_taxonomy"
    ].copy()

    mentions = mentions_all.loc[
        mentions_all["classification_status"] != "excluded_taxonomy"
    ].copy()

    mentions.to_csv(paths["mentions"], index=False)
    excluded.to_csv(paths["excluded"], index=False)

    mentions.loc[
        mentions["manual_review"]
    ].to_csv(paths["review"], index=False)

    mentions.loc[
        mentions["classification_status"] == "unmatched"
    ].to_csv(paths["unmatched"], index=False)

    summary_group_cols = [
        col for col in group_cols if col in mentions.columns
    ] + [
        "normalized_name",
        "taxid",
        "rank",
        "class",
        "order",
        "family",
        "genus",
        "species",
        "host_group",
    ]

    classified = mentions.loc[
        mentions["classification_status"] == "classified"
    ]

    if not classified.empty:
        summary = (
            classified.groupby(summary_group_cols, dropna=False)
            .agg(
                n_mentions=("matched_text", "size"),
                n_pmids=(id_col, "nunique"),
                pmids=(
                    id_col,
                    lambda x: ";".join(map(str, sorted(set(x.dropna())))),
                ),
                extractors=(
                    "extractor",
                    lambda x: ";".join(sorted(set(x.dropna()))),
                ),
                confidence_levels=(
                    "confidence",
                    lambda x: ";".join(sorted(set(x.dropna()))),
                ),
                example_sentence=("sentence", "first"),
            )
            .reset_index()
            .sort_values(
                ["n_pmids", "n_mentions"],
                ascending=False,
            )
        )
    else:
        summary = pd.DataFrame()

    summary.to_csv(paths["summary"], index=False)

    pmid_summary = make_pmid_host_summary(
        articles,
        mentions_all,
        id_col,
        group_cols,
        text_cols,
    )

    pmid_summary.to_csv(paths["pmid_summary"], index=False)


if __name__ == "__main__":
    main()
