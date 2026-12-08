import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

## VIASH START
par = {
  "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
  "output": "output.anndata.zarr",
}
meta = {
  "name": "pseudobulk",
}
## VIASH END

print(">> Read input", flush=True)
adata = ad.read_zarr(par["input"])
print(adata, flush=True)

print(">> Sum the counts of the cells of each sample", flush=True)
codes, samples = pd.factorize(adata.obs["sample_id"].astype(str), sort=True)
counts_in = adata.layers["counts"]
# one row per sample, with a 1 for each of its cells
membership = sp.csr_matrix(
  (np.ones(adata.n_obs, dtype=counts_in.dtype), (codes, np.arange(adata.n_obs))),
  shape=(len(samples), adata.n_obs),
)
counts = sp.csr_matrix(membership @ counts_in)
n_cells = np.bincount(codes, minlength=len(samples))
print(f"{len(samples)} samples, from {n_cells.min()} to {n_cells.max()} cells each", flush=True)

print(">> Normalize to log CP10k", flush=True)
library_size = np.asarray(counts.sum(axis=1)).ravel()
normalized = sp.diags(1e4 / library_size) @ counts.astype(np.float64)
normalized = sp.csr_matrix(normalized)
normalized.data = np.log1p(normalized.data)

# the batch of each sample, joined with "+" in the rare case that its cells differ
batch = (
  adata.obs.assign(sample=adata.obs["sample_id"].astype(str), batch=adata.obs["batch"].astype(str))
  .groupby("sample", observed=True)["batch"]
  .agg(lambda values: "+".join(sorted(set(values))))
  .reindex(samples)
)

print(">> Write output", flush=True)
output = ad.AnnData(
  obs=pd.DataFrame(
    {
      "sample_id": samples,
      "batch": batch.to_numpy(),
      "cell_type": "pseudobulk",
      "n_cells": n_cells,
    },
    index=pd.Index(samples),
  ),
  var=adata.var.copy(),
  layers={"counts": counts, "normalized": normalized},
  uns=dict(adata.uns),
)
print(output, flush=True)
output.write_zarr(par["output"])
