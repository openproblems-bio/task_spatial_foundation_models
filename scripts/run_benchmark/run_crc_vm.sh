#!/bin/bash

# The benchmark on the CRC atlas (MSI vs MSS) on a single machine with GPUs, such as a VM with
# H100s (scripts/run_benchmark/labels_vm.config; set its cpus and memory first). Builds the
# dataset with its loader if it is not there yet (downloads the 31 GB CELLxGENE file once),
# processes it, and runs the benchmark. Every step resumes: rerun the script after a failure,
# or to add methods, and only what changed runs again.
#
# With `paired`, it also builds the tumor and normal pairs of the CRC atlas
# (scripts/create_resources/crc_paired.py, read over HTTP) and runs the directional metrics on
# them, with pca, hvg_expression and scvi only.
#
# Needs Docker with GPUs, Viash, Nextflow, uv, and `lamin login` for the test resources.

set -e
REPO_ROOT=$(git rev-parse --show-toplevel)
cd "$REPO_ROOT"
CONFIG=scripts/run_benchmark/labels_vm.config

echo ">> Build the components and their Docker images"
viash ns build --parallel --setup cachedbuild

DATASET=resources/datasets/crc_atlas_msi/dataset.anndata.zarr
if [ ! -d "$DATASET" ]; then
  echo ">> Build the CRC dataset"
  uv run scripts/create_resources/cellxgene_source_h5ad.py --ids crc_atlas_msi
fi

echo ">> Process the CRC dataset"
nextflow run . -resume -main-script target/nextflow/workflows/process_datasets/main.nf -profile docker -c "$CONFIG" \
  --id crc_atlas_msi --input "$DATASET" \
  --obs_sample sample_id --obs_label label --obs_study study_id --obs_technical "assay;batch" \
  --obs_replicate_group replicate_group --obs_replicate_region replicate_region \
  --obs_outcomes "tumor_grade:ordinal:G1<G1-G2<G2<G2-G3<G3<G3-G4;tumor_stage:ordinal:I<II<III<IV;CMS_type:nominal;KRAS_status:binary;age:continuous" \
  --output_dataset '$id/dataset.anndata.zarr' --output_solution '$id/solution.anndata.zarr' --output_state '$id/state.yaml' \
  --publish_dir resources/processed

echo ">> Run the benchmark on it"
# the cell embeddings are kept (--store_steps method), for later runs of other aggregations
nextflow run . -resume -main-script target/nextflow/workflows/run_benchmark/main.nf -profile docker -c "$CONFIG" \
  -with-trace resources/results/crc_atlas_msi/trace.txt \
  --id crc_atlas_msi \
  --input_dataset resources/processed/crc_atlas_msi/dataset.anndata.zarr \
  --input_solution resources/processed/crc_atlas_msi/solution.anndata.zarr \
  --store_steps method \
  --output_state state.yaml --publish_dir resources/results/crc_atlas_msi

if [ "$1" == "paired" ]; then
  PAIRED=resources/datasets/crc_atlas_msi_paired/dataset.anndata.zarr
  if [ ! -d "$PAIRED" ]; then
    echo ">> Build the tumor and normal pairs of the CRC atlas"
    uv run scripts/create_resources/crc_paired.py
  fi
  nextflow run . -resume -main-script target/nextflow/workflows/process_datasets/main.nf -profile docker -c "$CONFIG" \
    --id crc_atlas_msi_paired --input "$PAIRED" \
    --obs_sample sample_id --obs_label label --obs_study study_id --obs_technical "assay;batch" \
    --obs_pair_id pair_id --obs_pair_role pair_role \
    --output_dataset '$id/dataset.anndata.zarr' --output_solution '$id/solution.anndata.zarr' --output_state '$id/state.yaml' \
    --publish_dir resources/processed
  nextflow run . -resume -main-script target/nextflow/workflows/run_benchmark/main.nf -profile docker -c "$CONFIG" \
    -with-trace resources/results/crc_atlas_msi_paired/trace.txt \
    --id crc_atlas_msi_paired \
    --input_dataset resources/processed/crc_atlas_msi_paired/dataset.anndata.zarr \
    --input_solution resources/processed/crc_atlas_msi_paired/solution.anndata.zarr \
    --methods_include "pca;hvg_expression;scvi" --metrics_include "direction_coherence;direction_probe" \
    --aggregations_exclude "abmil;mil_mean;pulsar" --consistency false \
    --output_state state.yaml --publish_dir resources/results/crc_atlas_msi_paired
fi
