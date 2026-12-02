suppressPackageStartupMessages({
  library(dplyr)
  library(magrittr)
  library(readr)
  library(ontologyIndex)
})


map_uberon_to_systems <- function(umls_uberon, cfg) {

  if (!file.exists(cfg$uberon_obo)) {
    stop("Cannot find uberon.obo file: ", cfg$uberon_obo, call. = FALSE)
  }

  message("Loading UBERON ontology: ", cfg$uberon_obo)

  # First load UBERON with is_a relationships so we can identify the
  # relationship terms descending from part_of.
  forRelationships <- get_ontology(
    cfg$uberon_obo,
    propagate_relationships = c("is_a")
  )

  relationships <- get_descendants(forRelationships, "part_of")

  # Re-load UBERON with the relationships used to connect anatomical terms
  # to larger anatomical systems.
  uberon <- get_ontology(
    cfg$uberon_obo,
    propagate_relationships = c(
      relationships,
      "contributes_to_morphology_of",
      "is_a"
    ),
    extract_tags = "everything"
  )

  # Get systems descending from anatomical system.
  anatomical_system_root <- cfg$anatomical_system_root

  sys_ids <- propagate_relations(
    uberon,
    anatomical_system_root,
    "is_a",
    use_inverse_relations = TRUE,
    exclude_roots = TRUE
  )

  message("Number of raw UBERON systems found: ", length(sys_ids))

  obo_ids <- unique(umls_uberon$uberon_id)
  obo_ids <- obo_ids[!is.na(obo_ids)]

  if (length(obo_ids) == 0) {

    message("No UBERON IDs found in input. Returning unmapped system columns.")

    umls_uberon$sys_id <- NA_character_
    umls_uberon$system_raw <- NA_character_
    umls_uberon$system_collapsed <- NA_character_

    return(umls_uberon)
  }

  # For each anatomical system, find which of our UBERON terms fall under it.
  term_sys_map <- lapply(
    sys_ids,
    function(x) {
      intersection_with_descendants(
        uberon,
        roots = x,
        terms = obo_ids
      )
    }
  )

  names(term_sys_map) <- sys_ids

  sys_df <- plyr::ldply(term_sys_map, data.frame)

  if (nrow(sys_df) == 0) {

    message("No UBERON-to-system mappings found. Returning unmapped system columns.")

    umls_uberon$sys_id <- NA_character_
    umls_uberon$system_raw <- NA_character_
    umls_uberon$system_collapsed <- NA_character_

    return(umls_uberon)
  }

  names(sys_df) <- c("sys_id", "uberon_id")
  sys_df$system_raw <- uberon$name[sys_df$sys_id]

  # Add manual exceptions for common valid anatomical terms that are missed
  # by the ontology traversal.
  if (!is.null(cfg$manual_exceptions) && length(cfg$manual_exceptions) > 0) {

    manual_df <- lapply(
      cfg$manual_exceptions,
      function(x) {
        data.frame(
          sys_id = x$sys_id,
          uberon_id = x$uberon_id,
          system_raw = x$sys_name,
          stringsAsFactors = FALSE
        )
      }
    )

    manual_df <- bind_rows(manual_df)

    sys_df %<>%
      bind_rows(manual_df) %>%
      distinct()
  }

  message("Number of UBERON-to-system mappings: ", nrow(sys_df))

  # Join system names back to the UMLS/UBERON matched terms.
  umls_systems <- umls_uberon %>%
    left_join(sys_df, by = "uberon_id")

  # Collapse raw UBERON system names to manually curated broader systems.
  if (isTRUE(cfg$collapse_systems) &&
      !is.null(cfg$translation_file) &&
      file.exists(cfg$translation_file)) {

    sys_trans <- read_csv(
      cfg$translation_file,
      show_col_types = FALSE
    )

    if (!all(c("raw", "collapsed") %in% names(sys_trans))) {
      stop(
        "System translation file must contain columns named 'raw' and 'collapsed'.",
        call. = FALSE
      )
    }

    if ("notes" %in% names(sys_trans)) {
      sys_trans %<>%
        select(-notes)
    }

    umls_systems %<>%
      left_join(sys_trans, by = c("system_raw" = "raw")) %>%
      mutate(
        system_collapsed = case_when(
          !is.na(collapsed) ~ collapsed,
          TRUE ~ system_raw
        )
      ) %>%
      select(-collapsed)

  } else {

    if (isTRUE(cfg$collapse_systems)) {
      message("System translation file not found. Keeping raw system names.")
    }

    umls_systems %<>%
      mutate(system_collapsed = system_raw)
  }

  umls_systems %<>%
    distinct()

  message("Rows after joining UBERON systems: ", nrow(umls_systems))
  message("Unique raw systems: ", length(unique(umls_systems$system_raw[!is.na(umls_systems$system_raw)])))
  message("Unique collapsed systems: ", length(unique(umls_systems$system_collapsed[!is.na(umls_systems$system_collapsed)])))

  return(umls_systems)
}
