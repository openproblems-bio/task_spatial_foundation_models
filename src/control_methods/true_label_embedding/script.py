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
  "name": "true_label_embedding",
}
## VIASH END

print(">> Read input", flush=True)
adata = ad.read_zarr(par["input"])
solution = ad.read_zarr(par["input_solution"])

print(">> Look up the label of the sample of each cell", flush=True)
sample_label = solution.obs["label"].astype(str)
cell_label = adata.obs["sample_id"].astype(str).map(sample_label)
assert not cell_label.isna().any(), "some cells belong to a sample that is not in the solution"

print(">> One-hot encode the labels", flush=True)
labels = sorted(sample_label.unique())
embedding = (cell_label.to_numpy()[:, None] == np.array(labels)[None, :]).astype(np.float64)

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
