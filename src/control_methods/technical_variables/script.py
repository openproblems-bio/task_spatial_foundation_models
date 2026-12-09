import anndata as ad
import numpy as np
import pandas as pd

## VIASH START
par = {
  "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "output": "output.anndata.zarr",
}
meta = {
  "name": "technical_variables",
}
## VIASH END

print(">> Read input", flush=True)
adata = ad.read_zarr(par["input"])
solution = ad.read_zarr(par["input_solution"])

covariates = list(solution.uns.get("technical_covariates", []))
sample_of_cell = adata.obs["sample_id"].astype(str)

print(f">> One-hot encode the technical variables of the sample of each cell: {covariates}", flush=True)
blocks = []
for covariate in covariates:
  value_of_cell = sample_of_cell.map(solution.obs[covariate].astype(str))
  assert not value_of_cell.isna().any(), "some cells belong to a sample that is not in the solution"
  values = np.unique(value_of_cell)
  blocks.append((value_of_cell.to_numpy()[:, None] == values[None, :]).astype(np.float64))
# without technical variables, every cell gets the same vector
embedding = np.concatenate(blocks, axis=1) if blocks else np.zeros((adata.n_obs, 1))
print(f"{embedding.shape[1]} dimensions", flush=True)

print(">> Write output", flush=True)
output = ad.AnnData(
  obs=pd.DataFrame(index=adata.obs_names),
  obsm={"X_emb": embedding},
  uns={
    "dataset_id": adata.uns["dataset_id"],
    "normalization_id": adata.uns["normalization_id"],
    "method_id": meta["name"],
  },
)
print(output, flush=True)
output.write_zarr(par["output"])
