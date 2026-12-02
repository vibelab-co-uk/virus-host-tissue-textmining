
import argparse
import os
from pathlib import Path

import duckdb
import yaml


BASE_FIELDS = [
    "candidate_id", "group_key", "virus_folder", "pmid",
    "virus_name", "title", "abstract", "host_mention",
    "host_normalized_name", "host_taxid", "host_rank",
    "tissue_mention", "tissue_canonical_name", "tissue_umls_id",
    "tissue_uberon_id", "anatomical_system", "candidate_scope",
    "sentence_distance", "evidence_context",
]

PREDICTION_FIELDS = [
    "relation_status", "anatomical_specificity",
    "include_anatomical_relation", "evidence_type",
    "infection_context", "evidence_quote", "llm_confidence",
    "llm_requires_manual_review", "llm_reason",
    "validation_status",
]

QUERY_FIELDS = [
    "group_key", "database_current_species", "virus_names",
    "virus_abbreviations", "historical_species_names",
    "abolished_species_names", "pubmed_terms",
]

REQUIRED = {
    "candidate_id", "group_key", "model_name",
    "relation_status", "evidence_context", "virus_name",
    "host_normalized_name", "host_mention",
    "tissue_canonical_name", "tissue_mention",
}


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def q(value):
    return '"' + str(value).replace('"', '""') + '"'


def lit(value):
    return "'" + str(value).replace("'", "''") + "'"


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="config/disagreement_agent.yml",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    source = Path(
        cfg["input"]["all_model_predictions_file"]
    ).expanduser().resolve()

    virus_source = Path(
        cfg["input"]["virus_query_file"]
    ).expanduser().resolve()

    output = Path(
        cfg["output"]["disagreement_file"]
    ).expanduser().resolve()

    settings = cfg.get("processing", {})
    disagreement = cfg["disagreement"]

    memory_limit = settings.get("memory_limit", "8GB")
    threads = int(settings.get("threads", 4))

    if threads < 1:
        raise ValueError("threads must be positive")

    if not source.is_file():
        raise FileNotFoundError(source)

    if not virus_source.is_file():
        raise FileNotFoundError(virus_source)

    output.parent.mkdir(parents=True, exist_ok=True)

    work_dir = (
        settings.get("work_dir")
        or os.environ.get("SLURM_TMPDIR")
        or str(output.parent / "_duckdb_work")
    )

    work = Path(work_dir).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)

    spill = work / "spill"
    spill.mkdir(exist_ok=True)

    db = duckdb.connect(str(work / "disagreement.duckdb"))

    try:
        db.execute(f"SET memory_limit={lit(memory_limit)}")
        db.execute(f"SET threads={threads}")
        db.execute(
            f"SET temp_directory={lit(spill.as_posix())}"
        )
        db.execute("SET preserve_insertion_order=true")

        src = (
            f"read_csv({lit(source.as_posix())}, "
            "all_varchar=true, sample_size=20000)"
        )

        virus_expr = (
            f"read_csv({lit(virus_source.as_posix())}, "
            "all_varchar=true)"
        )

        names = [
            row[0]
            for row in db.execute(
                f"DESCRIBE SELECT * FROM {src}"
            ).fetchall()
        ]

        missing = sorted(REQUIRED - set(names))

        if missing:
            raise ValueError(
                f"Missing required model columns: {missing}"
            )

        virus_names = [
            row[0]
            for row in db.execute(
                f"DESCRIBE SELECT * FROM {virus_expr}"
            ).fetchall()
        ]

        missing = sorted(
            set(QUERY_FIELDS) - set(virus_names)
        )

        if missing:
            raise ValueError(
                f"Missing required virus-query columns: {missing}"
            )

        min_models = int(
            disagreement.get("min_models_with_prediction", 2)
        )
        min_unique = int(
            disagreement.get("min_unique_relation_labels", 2)
        )
        min_disagreeing = int(
            disagreement.get("min_disagreeing_models", 2)
        )

        labels = disagreement.get(
            "relation_labels",
            ["positive", "negative", "uncertain", "not_asserted"],
        )

        if not labels:
            raise ValueError("relation_labels cannot be empty")

        selected = list(
            dict.fromkeys(
                BASE_FIELDS + PREDICTION_FIELDS + ["model_name"]
            )
        )

        available = [
            column for column in selected
            if column in names
        ]

        fields = []

        for name in available:
            if name in {
                "candidate_id", "group_key", "model_name"
            }:
                fields.append(
                    f"coalesce(trim({q(name)}), '') AS {q(name)}"
                )
            elif name == "relation_status":
                fields.append(
                    f"lower(coalesce(trim({q(name)}), '')) "
                    f"AS {q(name)}"
                )
            else:
                fields.append(q(name))

        allowed = ", ".join(
            lit(str(label).lower()) for label in labels
        )

        db.execute("DROP TABLE IF EXISTS readable")

        db.execute(f"""
            CREATE TABLE readable AS
            SELECT
                row_number() OVER () AS source_row,
                {', '.join(fields)}
            FROM {src}
            WHERE lower(trim(coalesce(relation_status, '')))
                IN ({allowed})
        """)

        duplicate_summary = db.execute("""
            SELECT
                count(*) AS pairs,
                coalesce(sum(n - 1), 0) AS extra_rows
            FROM (
                SELECT count(*) AS n
                FROM readable
                GROUP BY candidate_id, model_name
                HAVING count(*) > 1
            )
        """).fetchone()

        if duplicate_summary[0]:
            report = (
                output.parent /
                "duplicate_candidate_model_rows.csv"
            )

            db.execute(f"""
                COPY (
                    SELECT
                        candidate_id,
                        model_name,
                        count(*) AS n_rows,
                        count(DISTINCT relation_status)
                            AS n_distinct_labels,
                        string_agg(
                            DISTINCT relation_status,
                            '; ' ORDER BY relation_status
                        ) AS labels
                    FROM readable
                    GROUP BY candidate_id, model_name
                    HAVING count(*) > 1
                    ORDER BY model_name, candidate_id
                )
                TO {lit(report.as_posix())}
                (HEADER, DELIMITER ',')
            """)

            context_cols = [
                column for column in BASE_FIELDS
                if column in available
                and column != "candidate_id"
            ]

            compare_cols = context_cols + ["relation_status"]

            differences = ", ".join(
                f"count(DISTINCT coalesce({q(column)}, '<NULL>')) "
                f"AS {q('n_' + column)}"
                for column in compare_cols
            )

            db.execute(
                "DROP TABLE IF EXISTS duplicate_differences"
            )

            db.execute(f"""
                CREATE TABLE duplicate_differences AS
                SELECT
                    candidate_id,
                    model_name,
                    count(*) AS n_rows,
                    {differences}
                FROM readable
                GROUP BY candidate_id, model_name
                HAVING count(*) > 1
            """)

            conditions = " OR ".join(
                f'{q("n_" + column)} > 1'
                for column in compare_cols
            )

            ambiguous = db.execute(f"""
                SELECT count(*)
                FROM duplicate_differences
                WHERE {conditions}
            """).fetchone()[0]

            if ambiguous:
                audit = (
                    output.parent /
                    "ambiguous_candidate_model_duplicates.csv"
                )

                details = (
                    output.parent /
                    "ambiguous_candidate_model_full_rows.csv"
                )

                db.execute(f"""
                    COPY (
                        SELECT *
                        FROM duplicate_differences
                        WHERE {conditions}
                    )
                    TO {lit(audit.as_posix())}
                    (HEADER, DELIMITER ',')
                """)

                db.execute(f"""
                    COPY (
                        SELECT r.*
                        FROM readable r
                        SEMI JOIN (
                            SELECT candidate_id, model_name
                            FROM duplicate_differences
                            WHERE {conditions}
                        ) d
                        USING (candidate_id, model_name)
                        ORDER BY
                            r.candidate_id,
                            r.model_name,
                            r.source_row
                    )
                    TO {lit(details.as_posix())}
                    (HEADER, DELIMITER ',')
                """)

            db.execute(
                "DROP TABLE IF EXISTS duplicate_id_mapping"
            )

            db.execute("""
                CREATE TABLE duplicate_id_mapping AS
                SELECT
                    source_row,
                    candidate_id AS original_candidate_id,
                    model_name,
                    candidate_id || '__duplicate_' ||
                        cast(source_row AS VARCHAR)
                        AS new_candidate_id,
                    relation_status
                FROM (
                    SELECT
                        source_row,
                        candidate_id,
                        model_name,
                        relation_status,
                        row_number() OVER (
                            PARTITION BY candidate_id, model_name
                            ORDER BY source_row
                        ) AS occurrence
                    FROM readable
                ) ranked
                WHERE occurrence > 1
            """)

            mapping_path = (
                output.parent /
                "candidate_id_reassignment.csv"
            )

            db.execute(f"""
                COPY (
                    SELECT *
                    FROM duplicate_id_mapping
                    ORDER BY source_row
                )
                TO {lit(mapping_path.as_posix())}
                (HEADER, DELIMITER ',')
            """)

            collisions = db.execute("""
                SELECT count(*)
                FROM duplicate_id_mapping m
                JOIN readable r
                    ON r.candidate_id = m.new_candidate_id
            """).fetchone()[0]

            if collisions:
                raise ValueError(
                    f"Generated candidate IDs collide with "
                    f"{collisions} existing rows"
                )

            db.execute("""
                UPDATE readable AS r
                SET candidate_id = m.new_candidate_id
                FROM duplicate_id_mapping AS m
                WHERE r.source_row = m.source_row
            """)

            remaining = db.execute("""
                SELECT count(*)
                FROM (
                    SELECT candidate_id, model_name
                    FROM readable
                    GROUP BY candidate_id, model_name
                    HAVING count(*) > 1
                )
            """).fetchone()[0]

            if remaining:
                raise ValueError(
                    f"{remaining} duplicate candidate/model "
                    "pairs remain"
                )

        db.execute("DROP TABLE IF EXISTS label_counts")

        db.execute("""
            CREATE TABLE label_counts AS
            SELECT
                candidate_id,
                relation_status,
                count(*) AS n
            FROM readable
            GROUP BY 1, 2
        """)

        db.execute("DROP TABLE IF EXISTS candidate_stats")

        db.execute("""
            CREATE TABLE candidate_stats AS
            SELECT
                candidate_id,
                sum(n) AS n_models_with_prediction,
                count(*) AS n_unique_labels,
                max(n) AS modal_model_count
            FROM label_counts
            GROUP BY candidate_id
        """)

        db.execute("DROP TABLE IF EXISTS selected_stats")

        db.execute(f"""
            CREATE TABLE selected_stats AS
            SELECT
                *,
                (
                    modal_model_count >
                    n_models_with_prediction / 2.0
                ) AS has_strict_majority,
                CASE
                    WHEN modal_model_count >
                         n_models_with_prediction / 2.0
                    THEN
                        n_models_with_prediction -
                        modal_model_count
                    ELSE n_models_with_prediction
                END AS n_disagreeing_models
            FROM candidate_stats
            WHERE n_models_with_prediction >= {min_models}
              AND n_unique_labels >= {min_unique}
              AND (
                  modal_model_count <=
                      n_models_with_prediction / 2.0
                  OR n_models_with_prediction -
                      modal_model_count >= {min_disagreeing}
              )
        """)

        db.execute("DROP TABLE IF EXISTS selected_rows")

        db.execute("""
            CREATE TABLE selected_rows AS
            SELECT r.*
            FROM readable r
            SEMI JOIN selected_stats s
            USING (candidate_id)
        """)

        db.execute("DROP TABLE IF EXISTS selected_labels")

        db.execute("""
            CREATE TABLE selected_labels AS
            SELECT
                s.candidate_id,
                CASE
                    WHEN count(*) = 1
                    THEN min(l.relation_status)
                    ELSE 'tie'
                END AS modal_label
            FROM selected_stats s
            JOIN label_counts l
                ON s.candidate_id = l.candidate_id
                AND s.modal_model_count = l.n
            GROUP BY s.candidate_id
        """)

        models = [
            row[0]
            for row in db.execute("""
                SELECT DISTINCT model_name
                FROM selected_rows
                ORDER BY 1
            """).fetchall()
        ]

        keys = [
            model.strip()
            .replace("/", "_")
            .replace(" ", "_")
            .replace("-", "_")
            for model in models
        ]

        if len(set(keys)) != len(keys):
            raise ValueError(
                "Model names collide after normalising "
                "output column names"
            )

        base_available = [
            column for column in BASE_FIELDS
            if column in available
            and column != "candidate_id"
        ]

        base_expr = ", ".join(
            f"arg_min({q(column)}, source_row) AS {q(column)}"
            for column in base_available
        )

        db.execute("DROP TABLE IF EXISTS base")

        db.execute(f"""
            CREATE TABLE base AS
            SELECT
                candidate_id,
                {base_expr}
            FROM selected_rows
            GROUP BY candidate_id
        """)

        pred_available = [
            column for column in PREDICTION_FIELDS
            if column in available
        ]

        pivot_expr = []
        pred_cols = []

        for model, key in zip(models, keys):
            for field in pred_available:
                out_name = f"prediction__{key}__{field}"
                pred_cols.append(out_name)

                pivot_expr.append(
                    f"max(CASE WHEN model_name = {lit(model)} "
                    f"THEN {q(field)} END) AS {q(out_name)}"
                )

        db.execute("DROP TABLE IF EXISTS wide")

        db.execute(f"""
            CREATE TABLE wide AS
            SELECT
                candidate_id,
                {', '.join(pivot_expr)}
            FROM selected_rows
            GROUP BY candidate_id
        """)

        virus_cols = ", ".join(
            f"trim(coalesce({q(column)}, '')) AS {q(column)}"
            for column in QUERY_FIELDS
        )

        db.execute("DROP TABLE IF EXISTS viruses")

        db.execute(f"""
            CREATE TABLE viruses AS
            SELECT {virus_cols}
            FROM {virus_expr}
        """)

        duplicate_virus = db.execute("""
            SELECT group_key
            FROM viruses
            GROUP BY group_key
            HAVING count(*) > 1
            LIMIT 20
        """).fetchall()

        if duplicate_virus:
            raise ValueError(
                "Duplicate group_key values in virus query file: "
                f"{duplicate_virus}"
            )

        other_base = [
            column for column in base_available
            if column not in ("group_key", "virus_name")
        ]

        select_fields = [
            "b.candidate_id AS candidate_id",
            "COALESCE(NULLIF(TRIM(b.group_key), ''), "
            "v.group_key) AS group_key",
            "b.virus_name AS virus_name",
            *[
                f"v.{q(column)} AS {q(column)}"
                for column in QUERY_FIELDS[1:]
            ],
            "(v.group_key IS NOT NULL) AS virus_query_match",
            *[
                f"b.{q(column)} AS {q(column)}"
                for column in other_base
            ],
            "s.n_models_with_prediction",
            "s.n_unique_labels",
            "l.modal_label",
            "s.modal_model_count",
            "s.has_strict_majority",
            "s.n_disagreeing_models",
            *[
                f"w.{q(column)} AS {q(column)}"
                for column in pred_cols
            ],
        ]

        db.execute(f"""
            COPY (
                SELECT {', '.join(select_fields)}
                FROM base b
                JOIN selected_stats s
                    USING (candidate_id)
                JOIN selected_labels l
                    USING (candidate_id)
                JOIN wide w
                    USING (candidate_id)
                LEFT JOIN viruses v
                    ON COALESCE(
                        NULLIF(TRIM(b.group_key), ''),
                        TRIM(b.virus_name)
                    ) = v.group_key
            )
            TO {lit(output.as_posix())}
            (HEADER, DELIMITER ',')
        """)

    finally:
        db.close()


if __name__ == "__main__":
    run()
