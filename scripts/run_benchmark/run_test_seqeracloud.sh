#!/bin/bash

# get the root of the directory
REPO_ROOT=$(git rev-parse --show-toplevel)

# ensure that the command below is run from the root of the repository
cd "$REPO_ROOT"

# remove this when the test resources are on s3
echo "TODO: this script reads the test resources from s3, where they are not stored yet."
exit 1

set -e

resources_test_s3=s3://openproblems-data/resources_test/task_spatial_foundation_models
publish_dir_s3="s3://openproblems-nextflow/temp/results/$(date +%Y-%m-%d_%H-%M-%S)"

# write the parameters to file
cat > /tmp/params.yaml << HERE
id: cxg_mouse_pancreas_atlas
input_dataset: $resources_test_s3/cxg_mouse_pancreas_atlas/dataset.anndata.zarr
input_solution: $resources_test_s3/cxg_mouse_pancreas_atlas/solution.anndata.zarr
# the controls, the baselines and three models: all models would take too long for a test
methods_include: [no_information, true_label_embedding, technical_variables, clinical_variables, pca, cell_type_proportions, hvg_expression, scvi, scgpt, geneformer]
output_state: "state.yaml"
publish_dir: $publish_dir_s3
HERE

tw launch https://github.com/openproblems-bio/task_spatial_foundation_models.git \
  --revision build/main \
  --pull-latest \
  --main-script target/nextflow/workflows/run_benchmark/main.nf \
  --workspace 53907369739130 \
  --compute-env 6TeIFgV5OY4pJCk8I0bfOh \
  --params-file /tmp/params.yaml \
  --config common/nextflow_helpers/labels_tw.config \
  --labels task_spatial_foundation_models,test
