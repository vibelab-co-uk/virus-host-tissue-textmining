suppressPackageStartupMessages({
  library(dplyr)
  library(magrittr)
  library(readr)
  library(ontologyIndex)
  library(rols)
})


build_umls_to_uberon_map <- function(umls_terms, cfg) {

  if (!file.exists(cfg$ext_obo)) {
    stop("Cannot find ext.obo file: ", cfg$ext_obo, call. = FALSE)
  }

  message("Loading extended UBERON ontology: ", cfg$ext_obo)

  ext_ontology <- get_ontology(
    cfg$ext_obo,
    extract_tags = "everything"
  )

  xref_list <- ext_ontology$xref

  if (is.null(xref_list)) {
    stop("No xref field found in ext.obo.", call. = FALSE)
  }

  unique_terms <- umls_terms %>%
    distinct(concept_id, canonical_name)

  message("Unique UMLS tissue/anatomy concepts: ", nrow(unique_terms))

  uberon_ids <- names(xref_list)
  uberon_ids <- uberon_ids[grepl("^UBERON:", uberon_ids)]

  umls_to_uberon <- data.frame(
    concept_id = character(),
    uberon_id = character(),
    uberon_match_type = character(),
    stringsAsFactors = FALSE
  )

  for (uberon_id in uberon_ids) {

    xrefs <- xref_list[[uberon_id]]

    if (length(xrefs) == 0) {
      next
    }

    umls_ids <- xrefs[grepl("^UMLS:", xrefs)]
    umls_ids <- gsub("^UMLS:", "", umls_ids)
    umls_ids <- unique(umls_ids)

    if (length(umls_ids) == 0) {
      next
    }

    tmp <- data.frame(
      concept_id = umls_ids,
      uberon_id = uberon_id,
      uberon_match_type = "xref",
      stringsAsFactors = FALSE
    )

    umls_to_uberon %<>%
      bind_rows(tmp)
  }

  umls_to_uberon %<>%
    distinct()

  message("UMLS-to-UBERON mappings from xrefs: ", nrow(umls_to_uberon))
  message(
    "UMLS concepts mapped by xref: ",
    length(unique(umls_to_uberon$concept_id))
  )

  missing_terms <- unique_terms %>%
    filter(!(concept_id %in% umls_to_uberon$concept_id))

  message("UMLS concepts not mapped by xref: ", nrow(missing_terms))

  if (isTRUE(cfg$use_exact_ols) && nrow(missing_terms) > 0) {

    message("Running exact OLS queries for missing UMLS concepts.")

    ols_cache <- data.frame()

    if (isTRUE(cfg$cache_ols_queries) &&
        !is.null(cfg$ols_cache_file) &&
        file.exists(cfg$ols_cache_file)) {

      ols_cache <- read_csv(
        cfg$ols_cache_file,
        show_col_types = FALSE
      )

      message("Loaded existing OLS cache: ", cfg$ols_cache_file)
    }

    ols_results <- data.frame(
      concept_id = character(),
      canonical_name = character(),
      uberon_id = character(),
      uberon_label = character(),
      uberon_match_type = character(),
      stringsAsFactors = FALSE
    )

    for (i in seq_len(nrow(missing_terms))) {

      this_concept <- missing_terms$concept_id[i]
      this_name <- missing_terms$canonical_name[i]

      cached_hit <- data.frame()

      if (nrow(ols_cache) > 0) {
        cached_hit <- ols_cache %>%
          filter(
            concept_id == this_concept,
            canonical_name == this_name,
            uberon_match_type %in% c("exact_text", "exact_failed")
          )
      }

      if (nrow(cached_hit) > 0) {

        ols_results %<>%
          bind_rows(cached_hit)

      } else {

        qry <- OlsSearch(
          q = this_name,
          ontology = "uberon",
          exact = TRUE
        )

        if (qry@numFound == 0) {

          tmp <- data.frame(
            concept_id = this_concept,
            canonical_name = this_name,
            uberon_id = NA_character_,
            uberon_label = NA_character_,
            uberon_match_type = "exact_failed",
            stringsAsFactors = FALSE
          )

        } else {

          qry <- olsSearch(qry)
          qtrms <- as(qry, "data.frame")

          if ("type" %in% names(qtrms)) {
            qtrms %<>%
              filter(type != "ontology")
          }

          if (nrow(qtrms) == 0) {

            tmp <- data.frame(
              concept_id = this_concept,
              canonical_name = this_name,
              uberon_id = NA_character_,
              uberon_label = NA_character_,
              uberon_match_type = "exact_failed",
              stringsAsFactors = FALSE
            )

          } else {

            tmp <- data.frame(
              concept_id = this_concept,
              canonical_name = this_name,
              uberon_id = qtrms$obo_id[1],
              uberon_label = qtrms$label[1],
              uberon_match_type = "exact_text",
              stringsAsFactors = FALSE
            )
          }
        }

        ols_results %<>%
          bind_rows(tmp)

        if (isTRUE(cfg$cache_ols_queries) &&
            !is.null(cfg$ols_cache_file)) {

          ols_cache %<>%
            bind_rows(tmp) %>%
            distinct()

          cache_dir <- dirname(cfg$ols_cache_file)

          if (!dir.exists(cache_dir)) {
            dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE)
          }

          write_csv(ols_cache, cfg$ols_cache_file)
        }
      }

      if (i %% 25 == 0) {
        message("OLS queries checked: ", i, "/", nrow(missing_terms))
      }
    }

    ols_mapped <- ols_results %>%
      filter(!is.na(uberon_id)) %>%
      select(concept_id, uberon_id, uberon_match_type) %>%
      distinct()

    message("UMLS concepts mapped by exact OLS: ", length(unique(ols_mapped$concept_id)))

    umls_to_uberon %<>%
      bind_rows(ols_mapped) %>%
      distinct()
  }

  if (isTRUE(cfg$use_nonexact_ols)) {

    missing_terms <- unique_terms %>%
      filter(!(concept_id %in% umls_to_uberon$concept_id))

    message("UMLS concepts still unmapped before non-exact OLS: ", nrow(missing_terms))

    if (nrow(missing_terms) > 0) {

      message("Running non-exact OLS queries. These may be noisier.")

      nonexact_results <- data.frame(
        concept_id = character(),
        canonical_name = character(),
        uberon_id = character(),
        uberon_label = character(),
        uberon_match_type = character(),
        stringsAsFactors = FALSE
      )

      for (i in seq_len(nrow(missing_terms))) {

        this_concept <- missing_terms$concept_id[i]
        this_name <- missing_terms$canonical_name[i]

        qry <- OlsSearch(
          q = this_name,
          ontology = "uberon",
          exact = FALSE
        )

        if (qry@numFound == 0) {

          tmp <- data.frame(
            concept_id = this_concept,
            canonical_name = this_name,
            uberon_id = NA_character_,
            uberon_label = NA_character_,
            uberon_match_type = "nonexact_failed",
            stringsAsFactors = FALSE
          )

        } else {

          qry <- olsSearch(qry)
          qtrms <- as(qry, "data.frame")

          if ("type" %in% names(qtrms)) {
            qtrms %<>%
              filter(type != "ontology")
          }

          if (nrow(qtrms) == 0) {

            tmp <- data.frame(
              concept_id = this_concept,
              canonical_name = this_name,
              uberon_id = NA_character_,
              uberon_label = NA_character_,
              uberon_match_type = "nonexact_failed",
              stringsAsFactors = FALSE
            )

          } else {

            tmp <- data.frame(
              concept_id = this_concept,
              canonical_name = this_name,
              uberon_id = qtrms$obo_id[1],
              uberon_label = qtrms$label[1],
              uberon_match_type = "nonexact_text",
              stringsAsFactors = FALSE
            )
          }
        }

        nonexact_results %<>%
          bind_rows(tmp)

        if (i %% 25 == 0) {
          message("Non-exact OLS queries checked: ", i, "/", nrow(missing_terms))
        }
      }

      nonexact_mapped <- nonexact_results %>%
        filter(!is.na(uberon_id)) %>%
        select(concept_id, uberon_id, uberon_match_type) %>%
        distinct()

      message(
        "UMLS concepts mapped by non-exact OLS: ",
        length(unique(nonexact_mapped$concept_id))
      )

      umls_to_uberon %<>%
        bind_rows(nonexact_mapped) %>%
        distinct()
    }
  }

  if (isTRUE(cfg$one_uberon_per_umls)) {
    umls_to_uberon %<>%
      group_by(concept_id) %>%
      slice(1) %>%
      ungroup()
  }

  message("Final UMLS-to-UBERON mappings: ", nrow(umls_to_uberon))
  message(
    "Final mapped UMLS concepts: ",
    length(unique(umls_to_uberon$concept_id))
  )

  return(umls_to_uberon)
}


join_umls_to_uberon <- function(umls_terms, umls_to_uberon) {

  umls_uberon <- umls_terms %>%
    left_join(
      umls_to_uberon,
      by = "concept_id"
    )

  message("Rows after joining UMLS terms to UBERON: ", nrow(umls_uberon))
  message(
    "Rows with UBERON ID: ",
    sum(!is.na(umls_uberon$uberon_id))
  )
  message(
    "Unique UBERON IDs: ",
    length(unique(umls_uberon$uberon_id[!is.na(umls_uberon$uberon_id)]))
  )

  return(umls_uberon)
}
