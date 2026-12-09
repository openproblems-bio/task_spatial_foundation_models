import sys

import numpy as np
import scvi

## VIASH START
par = {
    "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
    "output": "output.anndata.zarr",
    "n_hvg": 2000,
    "n_latent": 30,
    "max_epochs": None,
    "batch_key": "batch",
}
meta = {"name": "scvi", "resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from embedder_io import read_dataset, write_embedding  # noqa: E402

print(">>> Reading input", flush=True)
adata = read_dataset(par["input"])

n_hvg = min(par["n_hvg"], adata.n_vars)
hvg_idx = np.argsort(adata.var["hvg_score"].to_numpy())[::-1][:n_hvg]
x = adata[:, hvg_idx].copy()

print(">>> Training scVI", flush=True)
batch_key = par["batch_key"] or None
scvi.model.SCVI.setup_anndata(x, batch_key=batch_key)
model = scvi.model.SCVI(x, n_latent=par["n_latent"])
model.train(max_epochs=par["max_epochs"])

print(">>> Writing output", flush=True)
write_embedding(adata, model.get_latent_representation(), meta["name"], par["output"])
