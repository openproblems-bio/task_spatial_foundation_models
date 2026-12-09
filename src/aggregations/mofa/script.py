import anndata as ad
import numpy as np
import pandas as pd
from mofapy2.run.entry_point import entry_point

## VIASH START
par = {
  "input_dataset": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
  "input_embedding": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/embedding.anndata.zarr",
  "output": "output.anndata.zarr",
  "n_factors": 10,
  "min_cells": 10,
  "min_samples_fraction": 0.5,
  "seed": 0,
}
meta = {
  "name": "mofa",
}
## VIASH END

print(">> Read input", flush=True)
dataset = ad.read_zarr(par["input_dataset"])
embedding = ad.read_zarr(par["input_embedding"])

assert (embedding.obs_names == dataset.obs_names).all(), "the cells of the embedding and the dataset differ"

X = np.asarray(embedding.obsm["X_emb"], dtype=np.float64)
codes, samples = pd.factorize(dataset.obs["sample_id"].astype(str), sort=True)
type_codes, cell_types = pd.factorize(dataset.obs["cell_type"].astype(str), sort=True)
n_samples, n_types, n_dims = len(samples), len(cell_types), X.shape[1]

print(">> Make one view per cell type: the mean embedding of its cells in each sample", flush=True)
sums = np.zeros((n_samples, n_types, n_dims))
np.add.at(sums, (codes, type_codes), X)
counts = np.zeros((n_samples, n_types))
np.add.at(counts, (codes, type_codes), 1)
present = counts >= par["min_cells"]
means = np.where(present[:, :, None], sums / np.maximum(counts, 1)[:, :, None], np.nan)

kept = np.flatnonzero(present.mean(axis=0) >= par["min_samples_fraction"])
if len(kept) > 0:
  views = {cell_types[t]: means[:, t, :] for t in kept}
  print(f"{len(kept)} of {n_types} cell types have at least {par['min_cells']} cells in at least {par['min_samples_fraction']:.0%} of the samples", flush=True)
else:
  # no cell type is common enough: use all cells of each sample as one view
  all_sums = np.zeros((n_samples, n_dims))
  np.add.at(all_sums, codes, X)
  views = {"all_cells": all_sums / np.bincount(codes, minlength=n_samples)[:, None]}
  print(f"WARNING: no cell type has at least {par['min_cells']} cells in {par['min_samples_fraction']:.0%} of the samples, so all cells of each sample make up one view", flush=True)

n_factors = int(min(par["n_factors"], n_samples - 1))
print(f">> Fit MOFA with {n_factors} factors on {len(views)} views", flush=True)
model = entry_point()
model.set_data_options(scale_views=True)
model.set_data_matrix(
  [[matrix] for matrix in views.values()],
  likelihoods=["gaussian"] * len(views),
  views_names=list(views),
  groups_names=["samples"],
  samples_names=[list(samples)],
  features_names=[[f"{view}:{i}" for i in range(n_dims)] for view in views],
)
model.set_model_options(factors=n_factors)
model.set_train_options(iter=1000, convergence_mode="fast", seed=par["seed"], verbose=False, quiet=True)
model.build()
model.run()
factors = np.asarray(model.model.nodes["Z"].getExpectation(), dtype=np.float64)
print(f"{n_samples} samples, {factors.shape[1]} factors", flush=True)

print(">> Write output", flush=True)
output = ad.AnnData(
  obs=pd.DataFrame(index=pd.Index(samples)),
  obsm={"X_emb": factors},
  uns={
    "dataset_id": embedding.uns["dataset_id"],
    "normalization_id": embedding.uns["normalization_id"],
    "method_id": embedding.uns["method_id"],
    # coordinates, whose scale carries the distances between the samples: the metrics
    # only center them
    "representation_kind": "coordinates",
    "aggregation_id": meta["name"],
  },
)
print(output, flush=True)
output.write_zarr(par["output"])
