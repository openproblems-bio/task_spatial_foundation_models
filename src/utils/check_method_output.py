"""Run a foundation-model method on the test dataset and check its output.

Besides the format, this checks that rows still line up with the input cells:
the k-NN cell-type purity of the embedding must clearly beat the purity after
shuffling the rows. A row-order bug (as in task_batch_integration#130) gives
chance-level purity and fails here.

Unlike run_and_check_output, exit code 99 (non-applicable, e.g. a human-only
model on the mouse test dataset) counts as a skip, not a failure.

Environment variables, for running the test by hand:
- METHOD_TEST_INPUT: another input dataset, e.g. a human one
- METHOD_TEST_ARGS: extra arguments, e.g. "--model /path/to/weights.zip" for
  methods whose weights must be passed in (UCE, SCimilarity)
"""
import os
import subprocess
import sys

import anndata as ad
import numpy as np
from sklearn.neighbors import NearestNeighbors

## VIASH START
meta = {
    "executable": "target/executable/methods/scvi/scvi",
    "resources_dir": ".",
    "name": "scvi",
    "config": "src/methods/scvi/config.vsh.yaml",
}
## VIASH END

from openproblems.project import read_viash_config  # noqa: E402

config = read_viash_config(meta["config"])
arguments = {arg["name"]: arg for arg in config["all_arguments"]}

example = arguments["--input"]["example"]
if isinstance(example, list):  # viash stores examples as a list
    example = example[0]
input_path = os.environ.get("METHOD_TEST_INPUT") or os.path.join(meta["resources_dir"], example)
output_path = "output.anndata.zarr"
extra_args = os.environ.get("METHOD_TEST_ARGS", "").split()

required = [
    name for name, arg in arguments.items()
    if arg.get("required") and name not in ("--input", "--output")
]
missing = [name for name in required if name not in extra_args]
if missing:
    print(f"SKIP: required arguments {missing} not given in METHOD_TEST_ARGS")
    sys.exit(0)

cmd = [meta["executable"], "--input", input_path, "--output", output_path, *extra_args]
print(">> Running:", " ".join(cmd), flush=True)
proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print(proc.stdout, flush=True)
# exit_non_applicable exits with 99, but the viash executable wrapper turns that
# into 1 (only Nextflow sees the 99), so also look for the message it prints
if proc.returncode == 99 or (proc.returncode != 0 and "NON-APPLICABLE ERROR:" in proc.stdout):
    print("SKIP: the method reported the test dataset as non-applicable")
    sys.exit(0)
assert proc.returncode == 0, f"Method exited with code {proc.returncode}"

print(">> Checking output", flush=True)
adata = ad.read_zarr(input_path)
output = ad.read_zarr(output_path)
print(output)

assert "X_emb" in output.obsm, "Output has no obsm['X_emb']"
for key in ("dataset_id", "normalization_id", "method_id"):
    assert key in output.uns, f"Output has no uns['{key}']"
assert output.uns["method_id"] == meta["name"], "uns['method_id'] != component name"
assert output.n_obs == adata.n_obs, f"{output.n_obs} rows for {adata.n_obs} cells"
assert list(output.obs_names) == list(adata.obs_names), "obs_names differ from input"

emb = np.asarray(output.obsm["X_emb"], dtype=float)
assert emb.ndim == 2 and emb.shape[1] >= 2, f"Embedding has shape {emb.shape}"
assert np.isfinite(emb).all(), "Embedding contains NaN or inf"
assert (emb.std(axis=0) > 0).any(), "Embedding is constant"

labels = adata.obs["cell_type"].astype(str).to_numpy()


def knn_purity(x, k=10):
    idx = NearestNeighbors(n_neighbors=k + 1).fit(x).kneighbors(x)[1][:, 1:]
    return float((labels[idx] == labels[:, None]).mean())


rng = np.random.default_rng(0)
purity = knn_purity(emb)
shuffled = np.mean([knn_purity(emb[rng.permutation(len(emb))]) for _ in range(5)])
print(f"k-NN cell-type purity: {purity:.3f} (shuffled rows: {shuffled:.3f})")
assert purity > shuffled + 0.1, (
    "Embedding barely beats shuffled rows: rows are probably out of order with obs"
)
print(">> All checks passed")
