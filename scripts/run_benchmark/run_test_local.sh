#!/bin/bash

# get the root of the directory
REPO_ROOT=$(git rev-parse --show-toplevel)

# ensure that the command below is run from the root of the repository
cd "$REPO_ROOT"

set -e

echo "Running benchmark on test data"
echo "  Make sure to run 'scripts/project/build_all_docker_containers.sh'!"

# generate a unique id
RUN_ID="testrun_$(date +%Y-%m-%d_%H-%M-%S)"
publish_dir="temp/results/${RUN_ID}"

# the controls, the baselines and three models: all models would take too long for a test
nextflow run . \
  -main-script target/nextflow/workflows/run_benchmark/main.nf \
  -profile docker \
  -resume \
  -with-trace "$publish_dir/trace.txt" \
  -c common/nextflow_helpers/labels_ci.config \
  --id cxg_mouse_pancreas_atlas \
  --input_dataset resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr \
  --input_solution resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr \
  --methods_include "no_information;true_label_embedding;technical_variables;clinical_variables;pca;cell_type_proportions;hvg_expression;scvi;scgpt;geneformer" \
  --output_state state.yaml \
  --publish_dir "$publish_dir"
