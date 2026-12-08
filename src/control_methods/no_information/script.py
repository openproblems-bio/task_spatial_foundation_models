import anndata as ad
import numpy as np
import pandas as pd

## VIASH START
par = {
  "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "output": "output.anndata.zarr",
  "n_dims": 50,
}
meta = {
  "name": "no_information",
}
## VIASH END

print(">> Read input", flush=True)
adata = ad.read_zarr(par["input"])

print(f">> Embed every cell by the same {par['n_dims']}-dimensional vector of zeros", flush=True)
embedding = np.zeros((adata.n_obs, par["n_dims"]))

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
