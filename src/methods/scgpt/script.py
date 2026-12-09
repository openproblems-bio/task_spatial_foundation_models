import os
import sys
import tempfile

import anndata as ad
import numpy as np
import scgpt
import torch

# scgpt's embed_data calls os.sched_getaffinity, which only exists on Linux
if not hasattr(os, "sched_getaffinity"):
    os.sched_getaffinity = lambda pid: set(range(os.cpu_count()))

## VIASH START
par = {
    "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
    "output": "output.anndata.zarr",
    "model_name": "scGPT_human",
    "model": None,
    "n_hvg": 3000,
    "batch_size": 64,
    "chunk_size": 50000,
}
meta = {"name": "scgpt", "resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from embedder_io import read_dataset, require_human, require_var, unpack_model, write_embedding  # noqa: E402

print(">>> Reading input", flush=True)
adata = read_dataset(par["input"])
require_human(adata, "scGPT")
require_var(adata, "feature_name", "scGPT")

print(">>> Getting model", flush=True)
if par["model"] is None:
    import gdown

    model_drive_ids = {
        "scGPT_human": "1oWh_-ZRdhtoGQ2Fw24HP41FgLoomVo-y",
        "scGPT_CP": "1_GROJTzXiAV8HB4imruOTk6PEGuNOcgB",
    }
    model_temp = tempfile.TemporaryDirectory()
    model_dir = model_temp.name
    url = f"https://drive.google.com/drive/folders/{model_drive_ids[par['model_name']]}"
    print(f"Downloading '{par['model_name']}' from {url}", flush=True)
    gdown.download_folder(url, output=model_dir, quiet=True)
else:
    model_dir, model_temp = unpack_model(par["model"])
print(f"Model directory: '{model_dir}': {os.listdir(model_dir)}", flush=True)

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
    print("WARNING: no CUDA device found, scGPT will be slow", flush=True)

if par["n_hvg"]:
    n_hvg = min(par["n_hvg"], adata.n_vars)
    print(f">>> Keeping the top {n_hvg} highly variable genes", flush=True)
    hvg_idx = np.argsort(adata.var["hvg_score"].to_numpy())[::-1][:n_hvg]
    x = adata[:, hvg_idx].copy()
else:
    x = adata.copy()
x.var["feature_name"] = x.var["feature_name"].astype(str)

# scGPT's binning densifies the whole matrix (>200 GiB for tabula_sapiens).
# Cells are binned and embedded independently, so chunking is exact
# (task_label_projection PR #37).
chunks = []
for start in range(0, x.n_obs, par["chunk_size"]):
    stop = min(start + par["chunk_size"], x.n_obs)
    print(f">>> Embedding cells {start}-{stop} of {x.n_obs}", flush=True)
    chunk = scgpt.tasks.embed_data(
        x[start:stop].copy(),
        model_dir=model_dir,
        gene_col="feature_name",
        batch_size=par["batch_size"],
        device=device,
        use_fast_transformer=False,
        # return_new_adata=True builds AnnData(..., dtype=...), which anndata >= 0.12
        # no longer accepts; with False the embedding is put in obsm['X_scGPT']
        return_new_adata=False,
    )
    chunks.append(np.asarray(chunk.obsm["X_scGPT"]))
embedding = np.concatenate(chunks)

print(">>> Writing output", flush=True)
write_embedding(adata, embedding, meta["name"], par["output"])
