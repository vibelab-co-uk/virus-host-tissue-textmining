
import argparse
import calendar
import re
import time
import xml.etree.ElementTree as ET
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
import yaml


ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

RESULT_COLUMNS = [
    "PMID",
    "Title",
    "Abstract",
    "matched_terms",
    "literal_term_matched",
]

_last_request_time = 0.0


def read_yaml(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def clean_filename(value, max_length=150):
    if pd.isna(value):
        return None

    value = str(value).strip()

    if value in {"", "nan", "None", "<NA>"}:
        return None

    value = re.sub(r'[<>:"/\\|?*]', "_", value)
    value = re.sub(r"\s+", "_", value).strip("._")

    return value[:max_length] if value else None


def choose_virus_folder_name(row, priority_columns, fallback):
    for column in priority_columns:
        if column in row.index:
            name = clean_filename(row[column])

            if name:
                return name

    return fallback


def add_date_filter(term, start_date, end_date):
    start = start_date.strftime("%Y/%m/%d")
    end = end_date.strftime("%Y/%m/%d")

    return f"({term}) AND ({start}:{end}[dp])"


def safe_request(
    url,
    params,
    email=None,
    api_key=None,
    retries=8,
    timeout=60,
    sleep_s=3,
):
    global _last_request_time

    params = params.copy()

    if email:
        params["email"] = email

    if api_key:
        params["api_key"] = api_key

    minimum_interval = 0.11 if api_key else 0.40
    last_error = None

    for attempt in range(retries):
        elapsed = time.monotonic() - _last_request_time

        if elapsed < minimum_interval:
            time.sleep(minimum_interval - elapsed)

        try:
            response = requests.get(
                url,
                params=params,
                timeout=timeout,
            )

            _last_request_time = time.monotonic()

            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                wait = (
                    float(retry_after)
                    if retry_after
                    else sleep_s * 2**attempt
                )
                last_error = requests.exceptions.HTTPError(
                    "NCBI rate limit exceeded (429)"
                )

                if attempt < retries - 1:
                    time.sleep(wait)

                continue

            response.raise_for_status()
            return response

        except requests.exceptions.RequestException as exc:
            last_error = exc

            if attempt < retries - 1:
                time.sleep(sleep_s * 2**attempt)

    raise RuntimeError(
        f"Failed after {retries} attempts for {url}: {last_error}"
    )


def esearch(term, retmax, cfg, label=None, retries=6):
    params = {
        "db": "pubmed",
        "term": term,
        "retmode": "xml",
        "retmax": retmax,
    }

    for attempt in range(retries):
        try:
            response = safe_request(
                ESEARCH,
                params,
                email=cfg["email"],
                api_key=cfg["api_key"],
            )

            root = ET.fromstring(response.text)
            error = root.findtext(".//ERROR")

            if error:
                raise RuntimeError(
                    f"ESearch error for {label or term}: {error}"
                )

            count = root.findtext(".//Count")

            if count is None:
                raise RuntimeError(
                    f"No <Count> found for {label or term}"
                )

            pmids = [
                node.text
                for node in root.findall(".//Id")
                if node.text
            ]

            return int(count), pmids

        except (
            requests.exceptions.RequestException,
            RuntimeError,
            ET.ParseError,
            ValueError,
        ):
            if attempt == retries - 1:
                raise

            time.sleep(2 * (attempt + 1))


def esearch_count(term, cfg, label=None):
    count, _ = esearch(term, 0, cfg, label)
    return count


def esearch_pmids(term, retmax, cfg, label=None):
    _, pmids = esearch(term, retmax, cfg, label)
    return pmids


def dedupe_preserve_order(items):
    return list(dict.fromkeys(items))


def month_date_range(year, month):
    last_day = calendar.monthrange(year, month)[1]

    return date(year, month, 1), date(year, month, last_day)


def split_date_range(start_date, end_date):
    days = (end_date - start_date).days + 1
    midpoint = start_date + timedelta(days=days // 2 - 1)

    return (
        (start_date, midpoint),
        (midpoint + timedelta(days=1), end_date),
    )


def collect_pmids_recursive(term, start_date, end_date, cfg):
    query = add_date_filter(term, start_date, end_date)
    label = f"{start_date} to {end_date}"

    count = esearch_count(query, cfg, label)

    if count == 0:
        return []

    if count <= cfg["max_per_query"]:
        return esearch_pmids(
            query,
            cfg["max_per_query"],
            cfg,
            label,
        )

    if start_date >= end_date:
        print(
            f"Warning: {label} contains {count} records; "
            f"retrieval is capped at {cfg['max_per_query']}."
        )

        return esearch_pmids(
            query,
            cfg["max_per_query"],
            cfg,
            label,
        )

    left, right = split_date_range(start_date, end_date)

    return (
        collect_pmids_recursive(term, *left, cfg)
        + collect_pmids_recursive(term, *right, cfg)
    )


def collect_pmids_for_query(term, cfg):
    total_count = esearch_count(term, cfg, "FULL QUERY")

    if total_count == 0:
        return 0, []

    if total_count <= cfg["max_per_query"]:
        pmids = esearch_pmids(
            term,
            cfg["max_per_query"],
            cfg,
            "FULL QUERY",
        )

        return total_count, dedupe_preserve_order(pmids)

    pmids = []

    for year in range(cfg["start_year"], cfg["end_year"] + 1):
        year_start = date(year, 1, 1)
        year_end = date(year, 12, 31)

        year_query = add_date_filter(term, year_start, year_end)
        year_count = esearch_count(year_query, cfg, f"YEAR {year}")

        if year_count == 0:
            continue

        if year_count <= cfg["max_per_query"]:
            pmids.extend(
                esearch_pmids(
                    year_query,
                    cfg["max_per_query"],
                    cfg,
                    f"YEAR {year}",
                )
            )
            continue

        for month in range(1, 13):
            month_start, month_end = month_date_range(year, month)
            month_query = add_date_filter(term, month_start, month_end)
            label = f"MONTH {year}-{month:02d}"

            month_count = esearch_count(month_query, cfg, label)

            if month_count == 0:
                continue

            if month_count <= cfg["max_per_query"]:
                pmids.extend(
                    esearch_pmids(
                        month_query,
                        cfg["max_per_query"],
                        cfg,
                        label,
                    )
                )
            else:
                pmids.extend(
                    collect_pmids_recursive(
                        term,
                        month_start,
                        month_end,
                        cfg,
                    )
                )

    return total_count, dedupe_preserve_order(pmids)


def get_full_text(element):
    if element is None:
        return ""

    return "".join(element.itertext()).strip()


def fetch_pubmed_records_from_pmids(pmids, cfg):
    records = []
    batch_size = cfg["efetch_batch_size"]

    for start in range(0, len(pmids), batch_size):
        batch = pmids[start:start + batch_size]

        response = safe_request(
            EFETCH,
            {
                "db": "pubmed",
                "id": ",".join(batch),
                "retmode": "xml",
            },
            email=cfg["email"],
            api_key=cfg["api_key"],
        )

        root = ET.fromstring(response.text)

        for article in root.findall(".//PubmedArticle"):
            abstract_parts = []

            for element in article.findall(".//AbstractText"):
                text = get_full_text(element)
                label = element.attrib.get("Label")

                if text:
                    abstract_parts.append(
                        f"{label}: {text}" if label else text
                    )

            records.append(
                {
                    "PMID": article.findtext(".//PMID"),
                    "Title": get_full_text(
                        article.find(".//ArticleTitle")
                    ),
                    "Abstract": " ".join(abstract_parts),
                }
            )

        time.sleep(cfg["request_sleep"])

    return pd.DataFrame(records)


def is_existing_result_nonempty(csv_path):
    if not csv_path.exists():
        return False

    try:
        return not pd.read_csv(
            csv_path,
            encoding="utf-8-sig",
        ).empty
    except Exception:
        return False


def build_pubmed_cfg(cfg):
    pubmed = cfg["pubmed"].copy()

    pubmed["email"] = pubmed.get("email", "")
    pubmed["api_key"] = pubmed.get("api_key", "")
    pubmed["start_year"] = int(pubmed.get("start_year", 1950))
    pubmed["end_year"] = int(
        pubmed.get("end_year") or date.today().year
    )
    pubmed["max_per_query"] = int(
        pubmed.get("max_per_query", 10000)
    )
    pubmed["efetch_batch_size"] = int(
        pubmed.get("efetch_batch_size", 100)
    )
    pubmed["request_sleep"] = float(
        pubmed.get("request_sleep", 0.35)
    )
    pubmed["skip_completed"] = bool(
        pubmed.get("skip_completed", False)
    )

    return pubmed


def extract_query_terms(search_term):
    if pd.isna(search_term):
        return []

    query = re.sub(r"\[[^\]]+\]", "", str(search_term))
    query = query.replace("(", " ").replace(")", " ")

    parts = re.split(
        r"\s+(?:OR|AND|NOT)\s+",
        query,
        flags=re.IGNORECASE,
    )

    terms = [
        part.strip().strip('"').strip("'").strip().rstrip("*").strip()
        for part in parts
    ]

    return dedupe_preserve_order(
        term for term in terms if term
    )


def find_matched_terms(title, abstract, query_terms):
    text = " ".join(
        "" if pd.isna(value) else str(value)
        for value in (title, abstract)
    )

    return "; ".join(
        term
        for term in query_terms
        if re.search(
            re.escape(term),
            text,
            flags=re.IGNORECASE,
        )
    )


def summary_record(
    index,
    folder,
    term,
    status,
    total=None,
    collected=None,
    saved=None,
):
    return {
        "row_index": index,
        "virus_folder": folder,
        "search_term": term,
        "pmids_found_total": total,
        "pmids_collected": collected,
        "papers_saved": saved,
        "status": status,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Download PubMed records for a table of virus queries."
    )

    parser.add_argument(
        "-c",
        "--config",
        default="config/pubmed_extraction.yml",
        help="Path to PubMed extraction YAML config.",
    )

    args = parser.parse_args()
    cfg = read_yaml(args.config)

    input_file = Path(cfg["input"]["file"])
    query_column = cfg["input"].get(
        "query_column",
        "pubmed_query",
    )

    base_output_dir = Path(cfg["output"]["base_dir"])
    summary_file = Path(cfg["output"]["summary_file"])

    result_file_prefix = cfg["output"].get(
        "result_file_prefix",
        "pubmed_results",
    )
    metadata_file_name = cfg["output"].get(
        "metadata_file",
        "query_metadata.csv",
    )

    priority_columns = cfg["folder_naming"].get(
        "priority_columns",
        ["Virus_Name", "ictv_current_species", "ncbi_species"],
    )

    metadata_columns = cfg.get(
        "metadata_columns",
        [
            "Virus_Name",
            "ictv_current_species",
            "ncbi_species",
            "pubmed_query",
        ],
    )

    pubmed_cfg = build_pubmed_cfg(cfg)

    if not input_file.exists():
        raise FileNotFoundError(
            f"Cannot find input query file: {input_file}"
        )

    base_output_dir.mkdir(parents=True, exist_ok=True)
    summary_file.parent.mkdir(parents=True, exist_ok=True)

    queries = pd.read_csv(input_file, encoding="utf-8-sig")
    queries.columns = queries.columns.str.strip()

    if query_column not in queries.columns:
        raise ValueError(
            f"Input file is missing query column: {query_column}"
        )

    summary_rows = []

    for index, row in queries.iterrows():
        search_term = row[query_column]

        if pd.isna(search_term) or str(search_term).strip() in {
            "",
            "nan",
            "None",
            "<NA>",
        }:
            summary_rows.append(
                summary_record(
                    index,
                    None,
                    None,
                    "skipped_no_query",
                    0,
                    0,
                    0,
                )
            )
            continue

        search_term = str(search_term).strip()

        folder = choose_virus_folder_name(
            row,
            priority_columns,
            f"virus_{index}",
        )

        virus_dir = base_output_dir / folder
        virus_dir.mkdir(parents=True, exist_ok=True)

        output_csv = (
            virus_dir / f"{result_file_prefix}_{folder}.csv"
        )
        metadata_csv = virus_dir / metadata_file_name

        if (
            pubmed_cfg["skip_completed"]
            and is_existing_result_nonempty(output_csv)
        ):
            summary_rows.append(
                summary_record(
                    index,
                    folder,
                    search_term,
                    "skipped_existing_output",
                )
            )
            continue

        try:
            total, pmids = collect_pmids_for_query(
                search_term,
                pubmed_cfg,
            )

            if total > 0 and not pmids:
                raise RuntimeError(
                    f"Query returned {total} results "
                    "but collected no PMIDs"
                )

            if pmids:
                results = fetch_pubmed_records_from_pmids(
                    pmids,
                    pubmed_cfg,
                )

                query_terms = extract_query_terms(search_term)

                results["matched_terms"] = results.apply(
                    lambda record: find_matched_terms(
                        record["Title"],
                        record["Abstract"],
                        query_terms,
                    ),
                    axis=1,
                )

                results["literal_term_matched"] = (
                    results["matched_terms"].str.strip().ne("")
                )

            else:
                results = pd.DataFrame(columns=RESULT_COLUMNS)

            results.to_csv(
                output_csv,
                index=False,
                encoding="utf-8-sig",
            )

            metadata = {
                column: row.get(column, "")
                for column in metadata_columns
            }

            metadata.update(
                {
                    "virus_folder": folder,
                    "search_term": search_term,
                    "pmids_found_total": total,
                    "pmids_collected": len(pmids),
                    "papers_saved": len(results),
                }
            )

            pd.DataFrame([metadata]).to_csv(
                metadata_csv,
                index=False,
                encoding="utf-8-sig",
            )

            summary_rows.append(
                summary_record(
                    index,
                    folder,
                    search_term,
                    "success",
                    total,
                    len(pmids),
                    len(results),
                )
            )

        except Exception as exc:
            print(f"Failed for row {index} ({folder}): {exc}")

            summary_rows.append(
                summary_record(
                    index,
                    folder,
                    search_term,
                    f"failed: {exc}",
                )
            )

        time.sleep(0.5)

    pd.DataFrame(summary_rows).to_csv(
        summary_file,
        index=False,
        encoding="utf-8-sig",
    )


if __name__ == "__main__":
    main()
