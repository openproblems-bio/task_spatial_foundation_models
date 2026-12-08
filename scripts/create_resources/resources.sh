#!/bin/bash

# get the root of the directory
REPO_ROOT=$(git rev-parse --show-toplevel)

# ensure that the command below is run from the root of the repository
cd "$REPO_ROOT"

# remove this when the common datasets with sample-level labels are chosen
echo "TODO: choose the common datasets with a sample-level label for this task, and pass"
echo "  obs_sample and obs_label for each of them (process_datasets fails without a label)."
echo "  Remove this message afterwards."
exit 1

cat > /tmp/params.yaml << 'HERE'
input_states: s3://openproblems-data/resources/datasets/**/state.yaml
rename_keys: 'input:output_dataset'
output_state: '$id/state.yaml'
settings: '{"output_dataset": "$id/dataset.anndata.zarr", "output_solution": "$id/solution.anndata.zarr"}'
publish_dir: s3://openproblems-data/resources/task_spatial_foundation_models/datasets/
HERE

tw launch https://github.com/openproblems-bio/task_spatial_foundation_models.git \
  --revision build/main \
  --pull-latest \
  --main-script target/nextflow/workflows/process_datasets/main.nf \
  --workspace 53907369739130 \
  --compute-env 6TeIFgV5OY4pJCk8I0bfOh \
  --params-file /tmp/params.yaml \
  --entry-name auto \
  --config common/nextflow_helpers/labels_tw.config \
  --labels task_spatial_foundation_models,process_datasets
