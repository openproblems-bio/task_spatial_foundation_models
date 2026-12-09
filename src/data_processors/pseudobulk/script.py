import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

## VIASH START
par = {
  "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
  "output": "output.anndata.zarr",
  "by_cell_type": False,
  "min_cells": 10,
}
meta = {
  "name": "pseudobulk",
}
## VIASH END

print(">> Read input", flush=True)
adata = ad.read_zarr(par["input"])
print(adata, flush=True)

# the columns a profile keeps: of its sample and cell type, and the others joined with
# "+" in the rare case that its cells differ
cells = pd.DataFrame(
  {
    "sample_id": adata.obs["sample_id"].astype(str).to_numpy(),
    "cell_type": adata.obs["cell_type"].astype(str).to_numpy() if par["by_cell_type"] else "pseudobulk",
    "batch": adata.obs["batch"].astype(str).to_numpy(),
  }
)
if "assay" in adata.obs:
  cells["assay"] = adata.obs["assay"].astype(str).to_numpy()

if par["by_cell_type"]:
  print(f">> Sum the counts of the cells of each cell type in each sample, if it has at least {par['min_cells']}", flush=True)
  group = cells["sample_id"] + "|" + cells["cell_type"]
else:
  print(">> Sum the counts of the cells of each sample", flush=True)
  group = cells["sample_id"]
codes, groups = pd.factorize(group, sort=True)
n_cells = np.bincount(codes, minlength=len(groups))
kept = n_cells >= (par["min_cells"] if par["by_cell_type"] else 1)
if par["by_cell_type"]:
  # every sample keeps at least its largest cell type, so that it is represented
  sample_of_group = pd.Series(groups).str.rsplit("|", n=1).str[0].to_numpy()
  for sample in np.unique(sample_of_group):
    members = np.flatnonzero(sample_of_group == sample)
    if not kept[members].any():
      kept[members[np.argmax(n_cells[members])]] = True
      print(f"{sample}: no cell type with {par['min_cells']} cells, keeps its largest ({n_cells[members].max()} cells)", flush=True)
print(f"{kept.sum()} of {len(groups)} profiles, from {n_cells[kept].min()} to {n_cells[kept].max()} cells each", flush=True)

profiles = (
  cells.assign(group=codes)
  .groupby("group")
  .agg(lambda values: "+".join(sorted(set(values))))
  .reindex(np.flatnonzero(kept))
)
profiles["n_cells"] = n_cells[kept]
profiles.index = pd.Index(groups[kept])

# one row per profile, with a 1 for each of its cells
cell_kept = kept[codes]
new_code = np.cumsum(kept) - 1
counts_in = adata.layers["counts"]
membership = sp.csr_matrix(
  (np.ones(cell_kept.sum(), dtype=counts_in.dtype), (new_code[codes[cell_kept]], np.flatnonzero(cell_kept))),
  shape=(kept.sum(), adata.n_obs),
)
counts = sp.csr_matrix(membership @ counts_in)

print(">> Normalize to log CP10k", flush=True)
library_size = np.asarray(counts.sum(axis=1)).ravel()
normalized = sp.diags(1e4 / library_size) @ counts.astype(np.float64)
normalized = sp.csr_matrix(normalized)
normalized.data = np.log1p(normalized.data)

print(">> Write output", flush=True)
output = ad.AnnData(
  obs=profiles,
  var=adata.var.copy(),
  layers={"counts": counts, "normalized": normalized},
  uns=dict(adata.uns),
)
print(output, flush=True)
output.write_zarr(par["output"])
