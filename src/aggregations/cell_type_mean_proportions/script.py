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
  "name": "cell_type_mean_proportions",
}
## VIASH END

print(">> Read input", flush=True)
dataset = ad.read_zarr(par["input_dataset"])
embedding = ad.read_zarr(par["input_embedding"])

assert (embedding.obs_names == dataset.obs_names).all(), "the cells of the embedding and the dataset differ"

print(">> Average the embedding of the cells of each cell type in each sample", flush=True)
codes, samples = pd.factorize(dataset.obs["sample_id"].astype(str), sort=True)
type_codes, cell_types = pd.factorize(dataset.obs["cell_type"].astype(str), sort=True)
X = np.asarray(embedding.obsm["X_emb"], dtype=np.float64)
n_samples, n_types, n_dims = len(samples), len(cell_types), X.shape[1]

# on a pseudobulk input, each row sums `n_cells` cells, and counts that many times
weights = dataset.obs["n_cells"].to_numpy(dtype=np.float64) if "n_cells" in dataset.obs else np.ones(len(X))

sums = np.zeros((n_samples, n_types, n_dims))
np.add.at(sums, (codes, type_codes), X * weights[:, None])
counts = np.zeros((n_samples, n_types))
np.add.at(counts, (codes, type_codes), weights)

# a cell type that a sample lacks gets the mean of that cell type over all cells
type_means = np.zeros((n_types, n_dims))
np.add.at(type_means, type_codes, X * weights[:, None])
type_means /= np.bincount(type_codes, weights=weights, minlength=n_types)[:, None]
means = np.where(
  counts[:, :, None] > 0,
  sums / np.maximum(counts, 1)[:, :, None],
  type_means[None, :, :],
)
proportions = counts / counts.sum(axis=1, keepdims=True)
representation = np.concatenate([means.reshape(n_samples, -1), proportions], axis=1)
print(
  f"{n_samples} samples, {n_types} cell types, {n_dims} dimensions: "
  f"{representation.shape[1]} dimensions in total. "
  f"{int((counts == 0).sum())} of {counts.size} pairs of a sample and a cell type have no cells",
  flush=True,
)

print(">> Write output", flush=True)
output = ad.AnnData(
  obs=pd.DataFrame(index=pd.Index(samples)),
  obsm={"X_emb": representation},
  uns={
    "dataset_id": embedding.uns["dataset_id"],
    "normalization_id": embedding.uns["normalization_id"],
    "method_id": embedding.uns["method_id"],
    "aggregation_id": meta["name"],
    # one block of features per cell type, and one for the proportions, so that the
    # metrics weigh each block as one feature, however many dimensions it has
    "feature_block_names": np.array([*cell_types, "proportions"], dtype=str),
    "feature_block_starts": np.array([*(i * n_dims for i in range(n_types)), n_types * n_dims]),
    "feature_block_ends": np.array([*((i + 1) * n_dims for i in range(n_types)), n_types * n_dims + n_types]),
  },
)
print(output, flush=True)
output.write_zarr(par["output"])
