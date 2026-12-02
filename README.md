# Virus-Host-Tissue Literature Mining Pipeline

## Pipeline order

The pipeline is organised into three main stages: Literature retrieval, Entity Extraction, and Relation Inference. Each stage writes its outputs into its own module folder, and the output from one stage becomes the input to the next.

<p align="center">
  <img src="assets/pipeline.jpg" alt="Pipeline" width="760">
</p>

### 1. PubMed extraction (3 in diagram)

The first step downloads PubMed records for each virus query listed in:

```text
data/input/virus_list.csv
```

The PubMed configuration is stored in:

```text
config/pubmed_extraction.yml
```
There is a spot within this config file to put your ncbi email and api access key, which speeds up any large queries. 
Once config file is set up, run:

```bash
python pubmed_extraction/scripts/extract_pubmed_records.py \
  --config config/pubmed_extraction.yml
```

This creates one folder per virus under:

```text
pubmed_extraction/output/pubmed_by_virus/
```

Each virus folder contains a PubMed results CSV and a metadata file describing the query that was used.

### 2. Combine PubMed results (4 in diagram)

After the per-virus PubMed searches have finished, combine them into one database for the classification step.

Run:

```bash
python pubmed_extraction/scripts/combine_pubmed_results.py \
  --config config/pubmed_extraction.yml
```

This creates:

```text
pubmed_extraction/output/combined_pubmed_results_with_group_key.csv
```

This file contains one row per PubMed record and includes:

```text
group_key
virus_folder
pmid
title
abstract
```

This combined file is the input to the PubMedBERT classifier.

### 3. PubMedBERT relevance classification (5 in diagram)

The next step applies the fine-tuned multilabel PubMedBERT model to classify abstracts as experimental and/or detection-relevant.

#### model safe tensor file
The trained model weights are not stored directly in the repository because the model.safetensors file exceeds GitHub’s standard file-size limit. The file is available from the repository’s Releases page. Download:

```text
  model.safetensors
```

and place it in:
```text
  pubmed_classification/model/best_model/
```
The classifier will not run unless model.safetensors is present in this directory.


The classification configuration is stored in:

```text
config/relevance_classification.yml
```

Run:

```bash
python pubmed_classification/scripts/classify_pubmedbert.py \
  --config config/relevance_classification.yml
```

This creates two files:

```text
pubmed_classification/output/classified_pubmed_results.csv
pubmed_classification/output/detection_positive_pubmed_results.csv
```

The first file contains predictions for all abstracts. The second file keeps only records where:

```text
detection_pred == 1
```

The detection-positive file is used as the input for UMLS tissue and host extraction/classification. If you wish to change this to both experimental and detection, then make sure to change the config file in both:
```text
config/umls_matching_tissues.yml
config/host_classification.yml
```

## 4. Host extraction and taxonomic classification (6a in diagram)

The host-classification stage searches the title and abstract of each detection-positive PubMed record for host mentions.

TaxoNERD is used to identify taxonomic names. Manually defined host terms provide additional coverage for common host names that may not be recognised by TaxoNERD.

Detected terms are matched against a local NCBI taxonomy dump to assign taxon IDs and lineage information.


#### NCBI taxonomy files

The NCBI taxonomy dump files are not included in this repository because they exceed GitHub’s file-size limits.

Download the current NCBI taxonomy dump from: [Here](<https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump.tar.gz>)





Extract the archive and copy the following files:

```text
names.dmp
nodes.dmp
```

into:

```text
data/host_tax/
```

The resulting directory should be:

```text
data/host_tax/
├── names.dmp
└── nodes.dmp
```

These files are required for the host taxonomic classification stage.


The host-classification configuration is stored in:

```text
config/host_classification.yml
```

The local NCBI taxonomy directory should contain:

```text
names.dmp
nodes.dmp
```

The location of this directory is set using `taxonomy.taxdump_dir` in the configuration file.

Run:

```bash
python host_classification/scripts/extract_host_mentions.py \
  --config config/host_classification.yml
```

The stage creates several outputs under:

```text
host_classification/output/
```

The mention-level outputs are:

```text
host_mentions_taxclassified.csv
host_mentions_all_taxonerd_candidates.csv
host_mentions_unmatched_taxa.csv
host_mentions_for_manual_review.csv
host_mentions_excluded_nonhost_taxa.csv
```

A taxonomic summary across viruses is written to:

```text
host_classification/output/host_summary_by_virus.csv
```

The main pipeline output is:

```text
host_classification/output/host_summary_by_pmid.csv
```

This file retains all rows and columns from:

```text
pubmed_classification/output/detection_positive_pubmed_results.csv
```

and appends PMID-level host results, including:

```text
n_hosts
hosts
host_taxids
host_ranks
host_groups
host_confidence_scores
host_confidence_labels
host_aliases_detected
host_evidence_sentences
unresolved_candidates
n_unresolved_candidates
needs_manual_review
```

The confidence scores are intended to support screening and manual review. They are not calibrated probabilities.

The TaxoNERD installation can be checked separately with:

```bash
python host_classification/scripts/extract_host_mentions.py \
  --config config/host_classification.yml \
  --test-taxonerd
```
### 5. UMLS entity extraction (6b in diagram)

The next step uses SciSpacy and the UMLS linker to extract biomedical entities from the detection-positive abstracts.

The UMLS matching configuration is stored in:

```text
config/umls_matching_tissues.yml
```

Run:

```bash
python umls_matching/scripts/extract_UMLS_terms.py \
  --config config/umls_matching_tissues.yml
```

This creates:

```text
umls_matching/output/umls_entities.csv
```

The UMLS entity output includes the linked UMLS concept, semantic type identifiers, linker score, sentence context, and local left/right context. These extra context columns are used to help filter ambiguous terms such as `segment`, `crop`, or `node`.

### 6. UMLS-to-UBERON tissue and system matching (6b in diagram)

This step filters UMLS entities to anatomy/tissue-relevant concepts, maps them to UBERON, and assigns broader anatomical systems.

Run:

```bash
Rscript umls_matching/scripts/run_umls_matching_tissues.R \
  --config config/umls_matching_tissues.yml
```

This creates the main tissue-matching outputs:

```text
umls_matching/output/01_umls_tissue_terms_filtered.csv
umls_matching/output/01_umls_tissue_terms_excluded.csv
umls_matching/output/02_umls_to_uberon_map.csv
umls_matching/output/02_umls_tissue_terms_uberon.csv
umls_matching/output/03_umls_tissue_systems.csv
```

The main final output is:

```text
umls_matching/output/03_umls_tissue_systems.csv
```

This file contains the filtered UMLS tissue terms, UBERON mappings, anatomical system assignments, sentence/context information, and the original abstract joined back at the final step.

### 7. Build Relation Candidates (7 in diagram)

This step combines detection-positive PubMed records, classified host mentions, and mapped tissue/anatomy mentions to generate candidate virus-host-tissue relations.

The configuration is stored in:

```text
config/relation_extraction.yml
```

The script joins the following files using `group_key`, `virus_folder`, and `pmid`:

```text
pubmed_classification/output/detection_positive_pubmed_results.csv
host_classification/output/host_mentions_taxclassified.csv
umls_matching/output/03_umls_tissue_systems.csv
```

Candidate pairs are identified from mentions occurring within the same sentence or adjacent sentences. Article-level matching is used when no sentence-level pairs are identified. Candidate generation settings, including sentence windows, host filtering, and maximum candidates per article, are defined in the YAML configuration.

Run:

```bash
python relation_extraction/scripts/build_relation_candidates.py \
  --config config/relation_extraction.yml
```

Output:

```text
relation_extraction/output/relation_candidates.csv
```

### 8. Run LLM Relation Extraction (8 in diagram)

This stage uses five open-weight instruction-tuned language models to classify candidate virus-host-tissue relations. Model details are provided in the table below.

The input is generated in Step 7:

```text
relation_extraction/output/relation_candidates.csv
```

Model selection, file paths, tokenisation settings, and inference parameters are defined in:

```text
config/relation_extraction.yml
```

#### Tokenisation for the LLMs to read

Before inference, candidate records are tokenised separately for each model using its corresponding tokeniser and chat template. The prompts are constructed using:

```text
relation_extraction/prompts/virus_host_tissue_relation.txt
```

Run:

```bash
for model in qwen ministral llama phi3 granite; do
  python relation_extraction/scripts/tokenise_relation_candidates.py \
    --config config/relation_extraction.yml \
    --model "$model"
done
```

The script processes candidates in batches and writes the tokenised prompts, including `input_ids_json` and `input_length`, to model-specific Parquet files. Tokenisation runs on a CPU without loading the full language models.

The Parquet output paths are defined in the `models` section of the configuration.

#### LLM inference

Following tokenisation, each model uses its corresponding Parquet file to generate structured virus-host-tissue relation classifications.

Run:

```bash
for model in qwen ministral llama phi3 granite; do
  python relation_extraction/scripts/run_llm_relation_extraction.py \
    --config config/relation_extraction.yml \
    --model "$model"
done
```

Models are loaded from their local directories. Inference processes the tokenised inputs in batches and saves predictions incrementally. Individual runs can be tested using `--test --limit 10` or resumed using `--resume`.

Each model produces a separate CSV containing candidate identifiers, relation classifications, evidence fields, raw model responses, and parsing results. Output paths are specified in the YAML configuration.

#### Output validation and model comparison

Following inference, model predictions are validated against the expected relation labels and evidence requirements. Invalid or malformed outputs are identified for separate review.

Run:

```bash
python relation_extraction/scripts/validate_llm_outputs.py \
  --config config/relation_extraction.yml
```

Validated predictions are subsequently combined across models to compare relation classifications and identify candidate-level disagreements.

Run:

```bash
python relation_extraction/scripts/analyse_llm_model_outputs.py \
  --output-root relation_extraction/output \
  --analysis-dir relation_extraction/output/model_comparison
```

The combined model predictions are saved under:

```text
relation_extraction/output/model_comparison/
```

These outputs provide the input for disagreement selection in Step 9.


### 9. Run Disagreement Agent (9 in diagram)

This stage identifies candidate virus-host-tissue relations for which the first-stage models produce conflicting classifications. Candidates are selected when at least two models return different relation labels. Where a strict majority exists, at least two model predictions must disagree with the majority label. Candidates without a strict majority are also retained.

The disagreement criteria, model settings, and output paths are defined in:

```text
config/disagreement_agent.yml
```

#### Identify disagreement candidates

The script reads the combined model predictions generated in Step 8 and identifies candidates meeting the disagreement criteria.

Run:

```bash
python disagreement_agent/scripts/build_disagreement_cases.py \
  --config config/disagreement_agent.yml
```

This creates:

```text
disagreement_agent/disagreement_candidates.csv
```

The output contains one row per disagreement candidate, including the original evidence, individual model predictions, and virus identity information.

#### Disagreement adjudication

Selected candidates are reassessed using Gemma 4. The adjudication model evaluates virus identity, host identity, anatomical identity, joint relation binding, and the supporting textual evidence before assigning a final relation classification.

The adjudication prompt is stored in:

```text
disagreement_agent/prompts/disagreement_agent.txt
```

Inference is performed in independently processed chunks to accommodate large datasets. Each candidate is evaluated using a single model call, and predictions are saved incrementally to support interrupted or resumed runs.

Run:

```bash
python disagreement_agent/scripts/run_disagreement_agents.py \
  --config config/disagreement_agent.yml \
  --chunk-index 0
```

To resume an interrupted chunk, add `--resume`. The chunk size and checkpoint frequency are defined in the configuration.

The adjudication agent returns the following fields:

| Output | Purpose |
|---|---|
| `virus_match`, `host_match`, `tissue_match` | Assess whether the evidence concerns the specified entities |
| `joint_binding` | Determines whether the virus, host, and tissue are linked in the same relation |
| `final_relation_status` | Assigns `positive`, `negative`, `uncertain`, or `not_asserted` |
| `anatomical_specificity` | Classifies the anatomical level of the tissue mention |
| `include_anatomical_relation` | Indicates whether the anatomical relation should be retained |
| `evidence_type`, `infection_context` | Records the evidence type and biological context |
| `evidence_quote` | Provides an exact quotation from the evidence text |
| `confidence` | Records confidence in the adjudicated classification |
| `requires_manual_review`, `resolution_status` | Identifies candidates requiring further review |

Each chunk produces a CSV containing the original candidate information, adjudicated classifications, validation results, and model responses. A corresponding JSON manifest records the input and inference settings.

Chunk-level outputs are saved in:

```text
disagreement_agent/output/chunks/
```

#### Combine adjudication results

After all chunks have been processed, their outputs must be combined into a single adjudication dataset. Resolved candidates and candidates requiring manual review are separated, and a summary of the adjudication results is generated.

The expected final outputs are:

```text
disagreement_agent/output/adjudicated_candidates.csv
disagreement_agent/output/adjudicated_resolved.csv
disagreement_agent/output/adjudicated_manual_review.csv
disagreement_agent/output/adjudication_summary.csv
```

These files are used in the final dataset generation stage.

### 10. Generate Final Dataset (10 in diagram)

This stage consolidates the first-stage relation classifications and the disagreement adjudication results into a final virus-host-tissue relation dataset.

Candidates that did not meet the disagreement criteria are retained using their first-stage classifications, while candidates selected for adjudication are updated using the disagreement agent's results. Records requiring further assessment are separated for manual review.

The configuration is stored in:

```text
config/final_dataset_generation.yml
```

Run:

```bash
python final_dataset_generation/scripts/generate_final_dataset.py \
  --config config/final_dataset_generation.yml
```

This creates:

```text
final_dataset_generation/output/final_candidate_relations.csv
final_dataset_generation/output/final_manual_review.csv
final_dataset_generation/output/final_positive_relations.csv
```

`final_candidate_relations.csv` contains the consolidated relation classifications. `final_manual_review.csv` contains records requiring further assessment, while `final_positive_relations.csv` contains the retained positive virus-host-tissue relations.


### Models we used in this pipeline: 
| Model | Model family | Approximate size | Role in pipeline | Description |
|---|---:|---:|---|---|
| `Qwen/Qwen3-1.7B` | Qwen 3 | 1.7B | First-stage relation extraction | Compact instruction-following language model supporting configurable reasoning and non-reasoning modes, multilingual text processing, and structured responses. |
| `Ministral-3-3B-Instruct-2512` | Ministral 3| 3B | First-stage relation extraction | Instruction-tuned transformer designed for computationally efficient inference, supporting multilingual text understanding and instruction-based generation. |
| `meta-llama/Llama-3.2-3B-Instruct` | Llama 3.2 | 3B | First-stage relation extraction | Instruction-tuned autoregressive transformer optimised for dialogue, text comprehension, and structured instruction-following tasks.|
| `microsoft/Phi-3-mini-128k-instruct` | Phi 3 | 3.8B | First-stage relation extraction | Lightweight, instruction-tuned transformer trained on curated and synthetic datasets, with an emphasis on reasoning, instruction adherence, and long-context processing. |
| `ibm-granite/granite-4.2-3b` | Granite 4.2 | 3 B | First-stage relation extraction | Compact reasoning-oriented transformer supporting configurable reasoning modes, instruction following, and structured output generation. |
| `google/gemma-4-E4B-it` | Gemma 4 | 8B total, 4.5B effective | Disagreement Agent | Instruction-tuned language model designed for efficient reasoning and structured text processing, used to independently reassess conflicting virus–host–tissue relation classifications against the original textual evidence. |


### 10. Final Dataset (10 in diagram)

This step combines all candidates from the llm relation extraction where no disagreement was found and the disagreement agents results into a streamline dataset. In addition, it provides a positive relation dataset. 

Run:
```bash
python final_dataset_generation/scripts/generate_final_dataset.py\
  --config config/final_dataset_generation.yml
```


Outputs: 

```text
final_dataset_generation/output/final_candidate_relations.csv
final_dataset_generation/output/final_manual_review.csv
final_dataset_generation/output/final_positive_relations.csv

```


## Full run order

From the repository root, run:

```bash
python pubmed_extraction/scripts/extract_pubmed_records.py \
  --config config/pubmed_extraction.yml

python pubmed_extraction/scripts/combine_pubmed_results.py \
  --config config/pubmed_extraction.yml

python pubmed_classification/scripts/classify_pubmedbert.py \
  --config config/relevance_classification.yml

python host_classification/scripts/extract_host_mentions.py \
  --config config/host_classification.yml

python umls_matching/scripts/extract_UMLS_terms.py \
  --config config/umls_matching_tissues.yml

Rscript umls_matching/scripts/run_umls_matching_tissues.R \
  --config config/umls_matching_tissues.yml

python relation_extraction/scripts/build_relation_candidates.py \
  --config config/relation_extraction.yml

for model in qwen ministral llama phi3 granite; do
  python relation_extraction/scripts/tokenise_relation_candidates.py \
    --config config/relation_extraction.yml \
    --model "$model"
done

for model in qwen ministral llama phi3 granite; do
  python relation_extraction/scripts/run_llm_relation_extraction.py \
    --config config/relation_extraction.yml \
    --model "$model"
done

python relation_extraction/scripts/validate_llm_outputs.py \
  --config config/relation_extraction.yml

python relation_extraction/scripts/analyse_llm_model_outputs.py \
  --output-root relation_extraction/output \
  --analysis-dir relation_extraction/output/model_comparison

python disagreement_agent/scripts/build_disagreement_cases.py \
  --config config/disagreement_agent.yml

python disagreement_agent/scripts/run_disagreement_agents.py \
  --config config/disagreement_agent.yml \
  --chunk-index 0

python final_dataset_generation/scripts/generate_final_dataset.py \
  --config config/final_dataset_generation.yml

```


## repository structure 
```
pipeline/
├── config/
│   ├── pubmed.yml
│   ├── relevance_classification.yml
│   ├── host_classification.yml
│   ├── umls_matching_tissues.yml
│   ├── relation_extraction.yml
│   ├── disagreement_agent.yml
│   └── final_dataset_generation.yml
├── data/
│   ├── input/
│   │   └── virus_list.csv
│   └── ontology/
│       ├── uberon.obo
│       └── ext.obo
├── pubmed_extraction/
│   ├── scripts/
│   │   ├── extract_pubmed_records.py
│   │   └── combine_pubmed_results.py
│   └── output/
├── pubmed_classification/
│   ├── scripts/
│   │   └── classify_pubmedbert.py
│   ├── model/
│   │   └── best_model/
│   └── output/
├── host_classification/
│   ├── scripts/
│   │   └── extract_host_mentions.py
│   └── output/
├── umls_matching/
│   ├── scripts/
│   │   ├── extract_UMLS_terms.py
│   │   └── run_umls_matching_tissues.R
│   ├── lib/
│   │   ├── io.R
│   │   ├── umls_filters.R
│   │   ├── uberon_mapping.R
│   │   └── uberon_systems.R
│   ├── cache/
│   └── output/
├── relation_extraction/
│   ├── scripts/
│   │   ├── build_relation_candidates.py
│   │   ├── run_llm_relation_extraction.py
│   │   ├── validate_llm_outputs.py
│   │   ├── analyse_llm_model_outputs.py
│   │   └── run_disagreement_agent.py
│   ├── prompts/
│   │   └── virus_host_tissue_relation.txt
│   └── output/
├── disagreement_agent/
│   ├── scripts/
│   │   ├── build_disagreement_cases.py
│   │   └── run_disagreement_agent.py
│   ├── prompts/
│   │   └── disagreement_agent.txt
│   └── output/
│       └── chunks/
├── final_dataset_generation/
│   ├── scripts/
│   │   └── generate_final_dataset.py
│   └── output/
└── README.md


```
