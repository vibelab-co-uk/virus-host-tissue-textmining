suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(stringr)
  library(magrittr)
})


filter_umls_tissue_terms <- function(umls, cfg) {

  allowed_tuis <- unlist(cfg$allowed_tuis)

# Expand rows with multiple UMLS semantic type identifiers

  umls_expanded <- umls %>%
    dplyr::mutate(
      temp_id = dplyr::row_number(),
      tui = strsplit(as.character(tuis), ",")
    ) %>%
    tidyr::unnest(tui) %>%
    dplyr::mutate(
      tui = stringr::str_trim(tui),
      score = as.numeric(score)
    )

  # Keep anatomy/tissue-relevant UMLS semantic types

  umls_tissue_all <- umls_expanded %>%
    filter(tui %in% allowed_tuis) %>%
    distinct()

  umls_tissue <- umls_tissue_all

  message("UMLS tissue/anatomy rows before filtering: ", nrow(umls_tissue))
  message("Unique UMLS concepts before filtering: ", length(unique(umls_tissue$concept_id)))

  # Apply raw entity-text filters

  # Remove very short terms unless they are known short anatomical terms
  umls_tissue %<>%
    filter(
      nchar(entity_text) >= cfg$min_chars |
        grepl(cfg$min_chars_exceptions_regex, entity_text, ignore.case = TRUE)
    )

  # Remove acronym-only terms, e.g. ILNs
  if (isTRUE(cfg$remove_acronym_only_terms)) {
    umls_tissue %<>%
      filter(grepl("[a-r]|[t-z]", entity_text))
  }

  # Apply UMLS linker score threshold
  umls_tissue %<>%
    filter(score >= cfg$score_threshold)
  
  # Remove common false-positive raw entity strings
  if (!is.null(cfg$raw_text_exclusion_regex) &&
      cfg$raw_text_exclusion_regex != "") {

    umls_tissue %<>%
      filter(
        !grepl(cfg$raw_text_exclusion_regex, entity_text) |
          grepl(
            cfg$raw_text_exclusion_exceptions_regex,
            entity_text,
            ignore.case = TRUE
          )
      )
  }

  # Clean and filter canonical UMLS names

  if (!is.null(cfg$canonical_stopword_regex) &&
      cfg$canonical_stopword_regex != "") {

    umls_tissue %<>%
      mutate(
        canonical_name = str_replace(
          canonical_name,
          regex(cfg$canonical_stopword_regex, ignore_case = TRUE),
          ""
        ),
        canonical_name = str_replace(canonical_name, "\\.", " "),
        canonical_name = str_squish(canonical_name)
      )
  }

  if (!is.null(cfg$canonical_exclusion_regex) &&
      cfg$canonical_exclusion_regex != "") {

    umls_tissue %<>%
      filter(
        !grepl(
          cfg$canonical_exclusion_regex,
          canonical_name,
          ignore.case = TRUE
        )
      )
  }

  # Store excluded terms for QC
  umls_tissue_excluded <- umls_tissue_all %>%
    filter(!(temp_id %in% umls_tissue$temp_id))

  umls_tissue %<>%
    select(-temp_id) %>%
    distinct()

  umls_tissue_excluded %<>%
    select(-temp_id) %>%
    distinct()

  message("UMLS tissue/anatomy rows after filtering: ", nrow(umls_tissue))
  message("Unique UMLS concepts after filtering: ", length(unique(umls_tissue$concept_id)))
  message("Excluded UMLS tissue/anatomy rows: ", nrow(umls_tissue_excluded))

  return(
    list(
      retained = umls_tissue,
      excluded = umls_tissue_excluded
    )
  )
}
