library(optparse)
library(yaml)
library(readr)


option_list <- list(
  make_option(
    c("-c", "--config"),
    type = "character",
    default = "config/umls_matching_tissues.yml",
    help = "Path to UMLS tissue-matching YAML config"
  )
)

opt <- parse_args(OptionParser(option_list = option_list))

source("umls_matching/R/io.R")
source("umls_matching/R/umls_filters.R")
source("umls_matching/R/uberon_mapping.R")
source("umls_matching/R/uberon_systems.R")

cfg <- yaml::read_yaml(opt$config)

out_dir <- cfg$output$directory
output_files <- cfg$output$files

ensure_dir(out_dir)

umls_raw <- read_umls_entities(cfg)

filtered <- filter_umls_tissue_terms(
  umls_raw,
  cfg$tissue_filtering
)

read_csv_path <- function(filename) {
  file.path(out_dir, filename)
}

write_csv(
  filtered$retained,
  read_csv_path(output_files$filtered_tissue_umls)
)

write_csv(
  filtered$excluded,
  read_csv_path(output_files$excluded_tissue_umls)
)

umls_to_uberon <- build_umls_to_uberon_map(
  umls_terms = filtered$retained,
  cfg = cfg$uberon_mapping
)

write_csv(
  umls_to_uberon,
  read_csv_path(output_files$umls_to_uberon_map)
)

umls_uberon <- join_umls_to_uberon(
  umls_terms = filtered$retained,
  umls_to_uberon = umls_to_uberon
)

write_csv(
  umls_uberon,
  read_csv_path(output_files$umls_with_uberon)
)

final_systems <- map_uberon_to_systems(
  umls_uberon = umls_uberon,
  cfg = cfg$uberon_systems
)

write_csv(
  final_systems,
  read_csv_path(output_files$final_tissue_systems)
)

