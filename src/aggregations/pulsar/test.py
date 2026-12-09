"""Run PULSAR on a stand-in UCE embedding of the COMBAT test cells.

There is no UCE embedding among the test resources (UCE needs 15 GB of weights
and a GPU), so random unit vectors of UCE's size stand in for it. This checks
that the component runs and writes one vector per sample; it says nothing about
the quality of the sample embeddings.
"""
import os
import subprocess

import anndata as ad
import numpy as np

## VIASH START
meta = {"executable": "target/executable/aggregations/pulsar/pulsar", "resources_dir": ".", "name": "pulsar"}
## VIASH END

dataset_path = os.path.join(
    meta["resources_dir"], "resources_test/task_spatial_foundation_models/combat/dataset.anndata.zarr"
)
dataset = ad.read_zarr(dataset_path)

rng = np.random.default_rng(0)
x = rng.normal(size=(dataset.n_obs, 1280))
x /= np.linalg.norm(x, axis=1, keepdims=True)  # UCE embeddings are L2-normalised
ad.AnnData(
    obs=dataset.obs[[]],
    obsm={"X_emb": x},
    uns={"dataset_id": dataset.uns["dataset_id"], "normalization_id": dataset.uns["normalization_id"], "method_id": "uce"},
).write_zarr("embedding.anndata.zarr")

cmd = [meta["executable"], "--input_dataset", dataset_path, "--input_embedding", "embedding.anndata.zarr", "--output", "output.anndata.zarr"]
print(">> Running:", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)

output = ad.read_zarr("output.anndata.zarr")
print(output)
samples = sorted(dataset.obs["sample_id"].astype(str).unique())
assert list(output.obs_names) == samples, "Output rows are not the samples of the dataset"
emb = np.asarray(output.obsm["X_emb"])
assert emb.shape == (len(samples), 512), f"Unexpected shape {emb.shape}"
assert np.isfinite(emb).all(), "Sample embedding contains NaN or inf"
assert len(np.unique(emb.round(6), axis=0)) == len(samples), "Samples got identical embeddings"
for key in ("dataset_id", "normalization_id", "method_id", "aggregation_id"):
    assert key in output.uns, f"Output has no uns['{key}']"
assert output.uns["aggregation_id"] == meta["name"]
print(">> All checks passed")
