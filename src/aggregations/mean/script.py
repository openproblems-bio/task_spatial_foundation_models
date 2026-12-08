import anndata as ad
import numpy as np
import pandas as pd

## VIASH START
par = {
  "input_dataset": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
  "input_embedding": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/embedding.anndata.zarr",
  "output": "output.anndata.zarr",
}
meta = {
  "name": "mean",
}
## VIASH END

print(">> Read input", flush=True)
dataset = ad.read_zarr(par["input_dataset"])
embedding = ad.read_zarr(par["input_embedding"])

assert (embedding.obs_names == dataset.obs_names).all(), "the cells of the embedding and the dataset differ"

print(">> Average the embedding of the cells of each sample", flush=True)
codes, samples = pd.factorize(dataset.obs["sample_id"].astype(str), sort=True)
X = np.asarray(embedding.obsm["X_emb"], dtype=np.float64)
sums = np.zeros((len(samples), X.shape[1]))
np.add.at(sums, codes, X)
n_cells = np.bincount(codes, minlength=len(samples))
mean = sums / n_cells[:, None]
print(f"{len(samples)} samples, {X.shape[1]} dimensions", flush=True)

print(">> Write output", flush=True)
output = ad.AnnData(
  obs=pd.DataFrame(index=pd.Index(samples)),
  obsm={"X_emb": mean},
  uns={
    "dataset_id": embedding.uns["dataset_id"],
    "normalization_id": embedding.uns["normalization_id"],
    "method_id": embedding.uns["method_id"],
    "aggregation_id": meta["name"],
  },
)
print(output, flush=True)
output.write_zarr(par["output"])
