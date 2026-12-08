import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

## VIASH START
par = {
  "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
  "output": "output.anndata.zarr",
  "n_hvg": 2000,
}
meta = {
  "name": "hvg_expression",
}
## VIASH END

print(">> Read input", flush=True)
adata = ad.read_zarr(par["input"])
print(adata, flush=True)

print(f">> Take the normalized expression of the {par['n_hvg']} most highly variable genes", flush=True)
hvg_score = adata.var["hvg_score"].to_numpy()
genes = np.argsort(-hvg_score, kind="stable")[: par["n_hvg"]]
X = adata.layers["normalized"][:, genes]
embedding = X.toarray() if sp.issparse(X) else np.asarray(X)
print(f"{embedding.shape[0]} cells, {embedding.shape[1]} genes", flush=True)

print(">> Write output", flush=True)
output = ad.AnnData(
  obs=pd.DataFrame(index=adata.obs_names),
  obsm={"X_emb": embedding.astype(np.float64)},
  uns={
    "dataset_id": adata.uns["dataset_id"],
    "normalization_id": adata.uns["normalization_id"],
    "method_id": meta["name"],
  },
)
print(output, flush=True)
output.write_zarr(par["output"])
