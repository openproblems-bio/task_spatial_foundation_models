# /// script
# requires-python = ">=3.12"
# dependencies = ["lamindb==2.12.2", "pyyaml"]
# ///
"""Test resources: COMBAT blood atlas, with a real sample-level label.

Runs one component of every step of the benchmark on the COMBAT common test dataset, so that each
component can be tested on the input it gets in the workflow: the data processor, one method,
one aggregation and one metric. The outputs are an example of every file format in `src/api`.

The common test dataset is made by `scripts/create_resources/cellxgene_source_h5ad.py` (16 samples,
2 per label, 100 cells each) and stored in LaminDB. Unlike the mouse pancreas atlas it has a
sample-level label: `.obs["label"]` is the COMBAT group of each sample (COVID-19 of each severity,
sepsis, flu, healthy), and `.obs["sample_id"]` the sample.

Run from the root of the repository, which needs Docker, Viash and read access to the LaminDB
instance in `.lamin/current_instance`:

    uv run scripts/create_test_resources/combat.py

This writes the outputs to `resources_test/task_spatial_foundation_models/combat`. With `--upload`,
which needs write access to the instance, the outputs are also stored as one collection, whose uri
is printed at the end; pin that version in `info.test_resources` of `_viash.yaml`.

Without Docker, `--native` runs the components in the current environment instead, which then needs
the Python packages of the components (e.g. the `openproblems` package, scanpy and scikit-learn):
run the script from that environment, e.g. `conda run -n <env> uv run ... --native`.
"""

import argparse
import os
import shutil
import subprocess
import sys

import lamindb as ln

sys.path.insert(0, "common/helper_functions")
import lamin_helpers as helpers  # noqa: E402

# the COMBAT common test dataset, the same version as in `info.test_resources` of `_viash.yaml`
COMMON_DATASET = "86dwEfcBOtqwT7jD0002"

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--upload", action="store_true", help="Also store the outputs in LaminDB.")
parser.add_argument("--native", action="store_true", help="Run the components without Docker.")
args = parser.parse_args()

output_dir = helpers.REPO_ROOT / f"resources_test/{helpers.TASK}/combat"
files = [
  "dataset.anndata.zarr",
  "solution.anndata.zarr",
  "embedding.anndata.zarr",
  "aggregated.anndata.zarr",
  "score.json",
]


def component_env():
  """The environment of the components: without the virtual environment of this script when native."""
  env = dict(os.environ)
  venv = env.pop("VIRTUAL_ENV", None)
  if args.native and venv:
    env["PATH"] = os.pathsep.join(p for p in env["PATH"].split(os.pathsep) if not p.startswith(venv))
  return env


def viash_run(component, **arguments):
  """Run a component of this repository."""
  cmd = ["viash", "run", f"src/{component}/config.vsh.yaml"]
  if args.native:
    cmd += ["-c", '.engines += {type: "native"}', "--engine", "native"]
  cmd += ["--"]
  for name, value in arguments.items():
    cmd += [f"--{name}", str(value)]
  subprocess.run(cmd, cwd=helpers.REPO_ROOT, check=True, env=component_env())


if args.upload:
  helpers.track("scripts/create_test_resources/combat.py")

dataset = ln.Artifact.get(COMMON_DATASET).cache()

# start from scratch, so that no output of an earlier run is left behind
for file in files:
  shutil.rmtree(output_dir / file, ignore_errors=True)
  (output_dir / file).unlink(missing_ok=True)
output_dir.mkdir(parents=True, exist_ok=True)

# process dataset, with the real sample-level label
viash_run(
  "data_processors/process_dataset",
  input=dataset,
  obs_sample="sample_id",
  obs_label="label",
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
    key=f"resources_test/{helpers.TASK}/combat",
    description=(
      "COMBAT blood atlas (16 samples, 2 per label), with the COMBAT group as the sample label, "
      "one cell embedding, its mean per sample and one score"
    ),
  )
  ln.finish()
