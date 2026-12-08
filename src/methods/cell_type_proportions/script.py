import anndata as ad
import numpy as np
import pandas as pd

## VIASH START
par = {
  "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
  "output": "output.anndata.zarr",
}
meta = {
  "name": "cell_type_proportions",
}
## VIASH END

print(">> Read input", flush=True)
adata = ad.read_zarr(par["input"])

print(">> One-hot encode the cell type of each cell", flush=True)
cell_types = adata.obs["cell_type"].astype(str).to_numpy()
types = np.unique(cell_types)
embedding = (cell_types[:, None] == types[None, :]).astype(np.float64)
print(f"{len(types)} cell types", flush=True)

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
