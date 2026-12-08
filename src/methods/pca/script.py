import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

## VIASH START
par = {
  "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
  "output": "output.anndata.zarr",
  "n_comps": 50,
  "n_hvg": 2000,
}
meta = {
  "name": "pca",
}
## VIASH END

print(">> Read input", flush=True)
adata = ad.read_zarr(par["input"])
print(adata, flush=True)

print(f">> Select the {par['n_hvg']} most highly variable genes", flush=True)
hvg_score = adata.var["hvg_score"].to_numpy()
genes = np.argsort(-hvg_score, kind="stable")[: par["n_hvg"]]
X = adata.layers["normalized"][:, genes]

# arpack needs fewer components than cells and genes
n_comps = min(par["n_comps"], X.shape[0] - 1, X.shape[1] - 1)
print(f">> Compute {n_comps} principal components", flush=True)
embedding = sc.pp.pca(X, n_comps=n_comps, svd_solver="arpack", random_state=0)

print(">> Write output", flush=True)
output = ad.AnnData(
  obs=pd.DataFrame(index=adata.obs_names),
  obsm={"X_emb": np.asarray(embedding, dtype=np.float64)},
  uns={
    "dataset_id": adata.uns["dataset_id"],
    "normalization_id": adata.uns["normalization_id"],
    "method_id": meta["name"],
  },
)
print(output, flush=True)
output.write_zarr(par["output"])
