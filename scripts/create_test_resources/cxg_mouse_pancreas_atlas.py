# /// script
# requires-python = ">=3.12"
# dependencies = ["lamindb==2.12.2", "pyyaml", "anndata", "numpy"]
# ///
"""Test resources: mouse pancreatic islet atlas.

Runs one component of every step of the benchmark on the common test dataset, so that each
component can be tested on the input it gets in the workflow: the data processor, one method,
one aggregation and one metric. The outputs are an example of every file format in `src/api`.

The common test dataset has no sample-level variable, so the data processor splits its
batches at random into two groups as a placeholder label, and this script adds random
clinical variables of each sample (a grade, a mutation, an age and a survival outcome) and a
pair of samples, so that every metric runs on the test resources. It has only 3 samples, too
few for any metric to be meaningful, so they are all run (`--ignore_applicability`).

Run from the root of the repository, which needs Docker, Viash and read access to the
LaminDB instance in `.lamin/current_instance` (`lamin login`, then `lamin connect` to that
instance once):

    uv run scripts/create_test_resources/cxg_mouse_pancreas_atlas.py

This writes the outputs to `resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas`,
where the component tests look for them. With `--upload`, which needs write access to the
LaminDB instance in `.lamin/current_instance`, the outputs are also stored as one collection,
whose uri is printed at the end. The collection gets a new version when the outputs change;
pin that version in `info.test_resources` of `_viash.yaml`.
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import lamindb as ln

sys.path.insert(0, "common/helper_functions")
import lamin_helpers as helpers  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--upload", action="store_true", help="Also store the outputs in LaminDB.")
args = parser.parse_args()

output_dir = helpers.REPO_ROOT / f"resources_test/{helpers.TASK}/cxg_mouse_pancreas_atlas"
files = [
  "dataset.anndata.zarr",
  "solution.anndata.zarr",
  "embedding.anndata.zarr",
  "aggregated.anndata.zarr",
  "aggregated_perturbed.anndata.zarr",
  "score.json",
]


def viash_run(component, **arguments):
  """Run a component of this repository."""
  cmd = ["viash", "run", f"src/{component}/config.vsh.yaml", "--"]
  for name, value in arguments.items():
    cmd += [f"--{name}", str(value)]
  subprocess.run(cmd, cwd=helpers.REPO_ROOT, check=True)


if args.upload:
  helpers.track("scripts/create_test_resources/cxg_mouse_pancreas_atlas.py")

# the common test dataset, the same version as the test resources in `_viash.yaml`
dataset = ln.Artifact.get("NcNUHGCs1hm3sYJ70005").cache()

# start from scratch, so that no output of an earlier run is left behind
for file in files:
  shutil.rmtree(output_dir / file, ignore_errors=True)
  (output_dir / file).unlink(missing_ok=True)
output_dir.mkdir(parents=True, exist_ok=True)

# random clinical variables of each sample, with a seed so that rerunning this script gives
# the same ones
adata = ad.read_zarr(dataset)
rng = np.random.default_rng(0)
samples = np.unique(adata.obs["batch"].astype(str))
# every variable with at least two values, as one with a single value is left out
clinical = {
  "grade": rng.permutation(np.resize(["G1", "G2", "G3"], len(samples))),
  "kras": rng.permutation(np.resize(["wt", "mut"], len(samples))),
  "age": rng.integers(30, 90, len(samples)).astype(float),
  "os_time": rng.uniform(1, 60, len(samples)),
  "os_event": rng.permutation(np.resize([1, 0], len(samples))),
  # the first two samples as a pair of a reference and a target, for the directional metrics
  "pair_id": np.array(["pair_1", "pair_1"] + [None] * (len(samples) - 2), dtype=object),
  "pair_role": np.array(["reference", "target"] + [None] * (len(samples) - 2), dtype=object),
}
row_of_cell = np.searchsorted(samples, adata.obs["batch"].astype(str).to_numpy())
for column, values in clinical.items():
  adata.obs[column] = values[row_of_cell]
with_clinical = Path(tempfile.mkdtemp()) / "dataset.anndata.zarr"
adata.write_zarr(with_clinical)

# process dataset, with a seed so that rerunning this script gives the same placeholder label
viash_run(
  "data_processors/process_dataset",
  input=with_clinical,
  random_label="true",
  seed=123,
  obs_outcomes="grade:ordinal:G1<G2<G3;kras:binary;age:continuous;os:survival:os_time,os_event",
  survival_clinical="age",
  obs_pair_id="pair_id",
  obs_pair_role="pair_role",
  ignore_applicability="true",
  output_dataset=output_dir / "dataset.anndata.zarr",
  output_solution=output_dir / "solution.anndata.zarr",
)

# run one method
viash_run(
  "methods/pca",
  input=output_dir / "dataset.anndata.zarr",
  output=output_dir / "embedding.anndata.zarr",
)

# run one aggregation
viash_run(
  "aggregations/mean",
  input_dataset=output_dir / "dataset.anndata.zarr",
  input_embedding=output_dir / "embedding.anndata.zarr",
  output=output_dir / "aggregated.anndata.zarr",
)

# the samples with perturbed copies of them, aggregated the same way, for the consistency metrics
scratch = Path(tempfile.mkdtemp())
viash_run(
  "data_processors/perturb_samples",
  input=output_dir / "dataset.anndata.zarr",
  input_embedding=output_dir / "embedding.anndata.zarr",
  output=scratch / "dataset_perturbed.anndata.zarr",
  output_embedding=scratch / "embedding_perturbed.anndata.zarr",
)
viash_run(
  "aggregations/mean",
  input_dataset=scratch / "dataset_perturbed.anndata.zarr",
  input_embedding=scratch / "embedding_perturbed.anndata.zarr",
  output=output_dir / "aggregated_perturbed.anndata.zarr",
)

# run one metric
viash_run(
  "metrics/balanced_accuracy",
  input_solution=output_dir / "solution.anndata.zarr",
  input_aggregated=output_dir / "aggregated.anndata.zarr",
  output=output_dir / "score.json",
)

print(f"Test resources written to {output_dir}")

if args.upload:
  # store every output as an artifact, in one collection
  helpers.save_collection(
    output_dir,
    files,
    key=f"resources_test/{helpers.TASK}/cxg_mouse_pancreas_atlas",
    description=(
      "Mouse pancreatic islet atlas (CELLxGENE), with a placeholder sample label and random "
      "clinical variables, one cell embedding, its mean per sample (also with perturbed copies "
      "of the samples) and one score"
    ),
  )
  ln.finish()
