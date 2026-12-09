import subprocess
import tempfile

import anndata as ad
import numpy as np
import pandas as pd
import sklearn.decomposition

## VIASH START
par = {
  "input_dataset": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
  "input_embedding": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/embedding.anndata.zarr",
  "output": "output.anndata.zarr",
  "n_pcs": 10,
  "dens": "auto",
  "dist_metric": "KL",
  "k": 50,
  "seed": 0,
}
meta = {
  "name": "gloscope",
  "resources_dir": "src/aggregations/gloscope",
  "temp_dir": "/tmp",
}
## VIASH END


def classical_mds(distances):
  """Coordinates whose Euclidean distances are as close as possible to `distances`, as R's cmdscale."""
  n = distances.shape[0]
  centering = np.eye(n) - np.ones((n, n)) / n
  gram = -0.5 * centering @ distances**2 @ centering
  eigenvalues, eigenvectors = np.linalg.eigh(gram)
  order = np.argsort(eigenvalues)[::-1]
  eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
  # only the dimensions with a positive eigenvalue are real
  keep = eigenvalues > 1e-10 * max(eigenvalues.max(), 0)
  if not keep.any():
    return np.zeros((n, 1))
  return eigenvectors[:, keep] * np.sqrt(eigenvalues[keep])


print(">> Read input", flush=True)
dataset = ad.read_zarr(par["input_dataset"])
embedding = ad.read_zarr(par["input_embedding"])

assert (embedding.obs_names == dataset.obs_names).all(), "the cells of the embedding and the dataset differ"

X = np.asarray(embedding.obsm["X_emb"], dtype=np.float64)
sample_ids = dataset.obs["sample_id"].astype(str).to_numpy()
samples = np.unique(sample_ids)

n_pcs = min(par["n_pcs"], X.shape[1], X.shape[0] - 1)
print(f">> Reduce the embedding to its first {n_pcs} principal components", flush=True)
X_pcs = sklearn.decomposition.PCA(n_components=n_pcs, random_state=par["seed"]).fit_transform(X)

# GloScope's mixture model cannot be fitted to small samples, and its nearest
# neighbours need fewer neighbours than the smallest sample has cells
min_cells = int(pd.Series(sample_ids).value_counts().min())
dens = par["dens"]
if dens == "auto":
  dens = "GMM" if min_cells >= 500 else "KNN"
k = min(par["k"], min_cells - 1)
print(f"the smallest sample has {min_cells} cells: density {dens}" + (f", {k} neighbours" if dens == "KNN" else ""), flush=True)

print(f">> Compute the GloScope divergences ({dens}, {par['dist_metric']}) between {len(samples)} samples", flush=True)
with tempfile.TemporaryDirectory(dir=meta["temp_dir"]) as tmp:
  np.savetxt(f"{tmp}/embedding.csv", X_pcs, delimiter=",", fmt="%.8g")
  with open(f"{tmp}/samples.txt", "w") as f:
    f.write("\n".join(sample_ids) + "\n")
  subprocess.run(
    [
      "Rscript",
      f"{meta['resources_dir']}/gloscope.R",
      f"{tmp}/embedding.csv",
      f"{tmp}/samples.txt",
      dens,
      par["dist_metric"],
      str(k),
      str(par["seed"]),
      f"{tmp}/divergences.csv",
    ],
    check=True,
  )
  divergences = pd.read_csv(f"{tmp}/divergences.csv", index_col=0)

divergences.index = divergences.index.astype(str)
divergences.columns = divergences.columns.astype(str)
D = divergences.loc[samples, samples].to_numpy()
# the divergences are estimated, so make them exactly symmetric and at least 0
D = np.clip((D + D.T) / 2, 0, None)
np.fill_diagonal(D, 0)

print(">> Place the samples by multidimensional scaling of the divergences", flush=True)
coordinates = classical_mds(D)
print(f"{len(samples)} samples, {coordinates.shape[1]} dimensions", flush=True)

print(">> Write output", flush=True)
output = ad.AnnData(
  obs=pd.DataFrame(index=pd.Index(samples)),
  obsm={"X_emb": coordinates},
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
