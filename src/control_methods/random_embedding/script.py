import anndata as ad
import numpy as np
import pandas as pd

## VIASH START
par = {
  "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "output": "output.anndata.zarr",
  "n_dims": 50,
  "seed": 0,
}
meta = {
  "name": "random_embedding",
}
## VIASH END

print(">> Read input", flush=True)
adata = ad.read_zarr(par["input"])

print(f">> Generate random embedding: {adata.n_obs} cells, {par['n_dims']} dimensions, seed {par['seed']}", flush=True)
rng = np.random.default_rng(par["seed"])
embedding = rng.standard_normal((adata.n_obs, par["n_dims"]))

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
