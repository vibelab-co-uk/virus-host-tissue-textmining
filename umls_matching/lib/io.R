suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
})


ensure_dir <- function(path) {
  if (!dir.exists(path)) {
    dir.create(path, recursive = TRUE, showWarnings = FALSE)
  }
}


read_umls_entities <- function(cfg) {
  
  input_file <- cfg$tissue_filtering$input_file
  
  if (!file.exists(input_file)) {
    stop("Cannot find UMLS input file: ", input_file, call. = FALSE)
  }
  
  umls <- readr::read_csv(input_file, show_col_types = FALSE)
  
  required_cols <- c(
    "group_key",
    "virus_folder",
    "pmid",
    "title",
    "text",
    "Canonical Name",
    "Concept ID",
    "TUI(s)",
    "Score",
    "start",
    "end"
  )
  
  missing_cols <- setdiff(required_cols, names(umls))
  
  if (length(missing_cols) > 0) {
    stop(
      "The UMLS entity file is missing required columns: ",
      paste(missing_cols, collapse = ", "),
      call. = FALSE
    )
  }
  
  if (!("experimental_pred" %in% names(umls))) {
    umls$experimental_pred <- NA_integer_
  }
  
  if (!("detection_pred" %in% names(umls))) {
    umls$detection_pred <- NA_integer_
  }
  
  if (!("start_char" %in% names(umls))) {
    umls$start_char <- NA_integer_
  }
  
  if (!("end_char" %in% names(umls))) {
    umls$end_char <- NA_integer_
  }
  
  if (!("n_words" %in% names(umls))) {
    umls$n_words <- stringr::str_count(umls$`text`, "\\S+")
  }
  
  if (!("sentence" %in% names(umls))) {
    umls$sentence <- NA_character_
  }
  
  if (!("left_context" %in% names(umls))) {
    umls$left_context <- NA_character_
  }
  
  if (!("right_context" %in% names(umls))) {
    umls$right_context <- NA_character_
  }
  
  umls <- umls %>%
    dplyr::rename(
      entity_text = `text`,
      canonical_name = `Canonical Name`,
      concept_id = `Concept ID`,
      tuis = `TUI(s)`,
      score = `Score`
    ) %>%
    dplyr::mutate(
      group_key = as.character(group_key),
      virus_folder = as.character(virus_folder),
      pmid = as.character(pmid),
      title = as.character(title),
      experimental_pred = as.integer(experimental_pred),
      detection_pred = as.integer(detection_pred),
      entity_text = as.character(entity_text),
      canonical_name = as.character(canonical_name),
      concept_id = as.character(concept_id),
      tuis = as.character(tuis),
      score = as.numeric(score),
      start = as.integer(start),
      end = as.integer(end),
      start_char = as.integer(start_char),
      end_char = as.integer(end_char),
      n_words = as.integer(n_words),
      sentence = as.character(sentence),
      left_context = as.character(left_context),
      right_context = as.character(right_context)
    )
  
  return(umls)
}


read_abstract_reference <- function(cfg) {
  
  if (is.null(cfg$abstract_reference$file)) {
    message("No abstract reference file provided.")
    return(NULL)
  }
  
  abstract_file <- cfg$abstract_reference$file
  
  if (!file.exists(abstract_file)) {
    stop("Cannot find abstract reference file: ", abstract_file, call. = FALSE)
  }
  
  abstracts <- read_csv(abstract_file, show_col_types = FALSE)
  
  required_cols <- c(
    "group_key",
    "virus_folder",
    "pmid",
    "title",
    "abstract"
  )
  
  missing_cols <- setdiff(required_cols, names(abstracts))
  
  if (length(missing_cols) > 0) {
    stop(
      "The abstract reference file is missing required columns: ",
      paste(missing_cols, collapse = ", "),
      call. = FALSE
    )
  }
  
  abstracts <- abstracts %>%
    dplyr::mutate(
      group_key = as.character(group_key),
      virus_folder = as.character(virus_folder),
      pmid = as.character(pmid),
      title = as.character(title),
      abstract = as.character(abstract)
    ) %>%
    dplyr::distinct(group_key, virus_folder, pmid, .keep_all = TRUE)
  
  message("Loaded abstract reference rows: ", nrow(abstracts))
  
  return(abstracts)
}


add_abstract_to_final_output <- function(final_systems, abstract_ref) {
  
  if (is.null(abstract_ref)) {
    message("No abstract reference table supplied. Final output will not include abstracts.")
    return(final_systems)
  }
  
  final_with_abstract <- final_systems %>%
    dplyr::left_join(
      abstract_ref %>%
        dplyr::select(group_key, virus_folder, pmid, abstract),
      by = c("group_key", "virus_folder", "pmid")
    )
  
  missing_abstracts <- sum(is.na(final_with_abstract$abstract))
  
  message("Rows in final output: ", nrow(final_with_abstract))
  message("Rows missing abstract after join: ", missing_abstracts)
  
  return(final_with_abstract)
}
