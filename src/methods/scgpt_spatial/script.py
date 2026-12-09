import hashlib
import json
import os
import sys
import tempfile
import urllib.request

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

# scgpt's embed_data calls os.sched_getaffinity, which only exists on Linux
if not hasattr(os, "sched_getaffinity"):
    os.sched_getaffinity = lambda pid: set(range(os.cpu_count()))

import scgpt  # noqa: E402

## VIASH START
par = {
    "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
    "output": "output.anndata.zarr",
    "model": None,
    "n_hvg": 0,
    "max_length": 1200,
    "batch_size": 64,
    "chunk_size": 10000,
}
meta = {"name": "scgpt_spatial", "resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from embedder_io import read_dataset, require_human, require_var, unpack_model, write_embedding  # noqa: E402

# Figshare article 28356068, version 1
MODEL_URL = "https://ndownloader.figshare.com/files/52163879"
MODEL_MD5 = "470d40fb77535afc2b4e7cffc0d665ef"

# genes are subsampled at random in cells with more than max_length genes
torch.manual_seed(0)
np.random.seed(0)

print(">>> Reading input", flush=True)
adata = read_dataset(par["input"])
require_human(adata, "scGPT-spatial")
require_var(adata, "feature_name", "scGPT-spatial")

print(">>> Getting model", flush=True)
if par["model"] is not None:
    model_dir, model_temp = unpack_model(par["model"])
else:
    download_temp = tempfile.TemporaryDirectory()
    archive = os.path.join(download_temp.name, "scGPT_spatial_v1.zip")
    print(f"Downloading {MODEL_URL}", flush=True)
    urllib.request.urlretrieve(MODEL_URL, archive)
    digest = hashlib.md5(open(archive, "rb").read()).hexdigest()
    assert digest == MODEL_MD5, "scGPT-spatial download does not match the Figshare checksum"
    model_dir, model_temp = unpack_model(archive)
print(f"Model directory: '{model_dir}': {os.listdir(model_dir)}", flush=True)

with open(os.path.join(model_dir, "vocab.json")) as f:
    vocab = json.load(f)
gene_means = pd.read_csv(os.path.join(model_dir, "all_dict_mean_std.csv"), index_col=0)["mean"]

print(">>> Selecting genes", flush=True)
symbols = adata.var["feature_name"].astype(str).to_numpy()
_, first = np.unique(symbols, return_index=True)
cols = np.array(sorted(j for j in first if symbols[j] in vocab))
if par["n_hvg"]:
    order = np.argsort(-adata.var["hvg_score"].to_numpy()[cols], kind="stable")
    cols = np.sort(cols[order[: par["n_hvg"]]])
print(f"{len(cols)} of {adata.n_vars} genes are in the scGPT vocabulary and used", flush=True)
x = sp.csr_matrix(adata.X[:, cols], dtype=np.float64)
x.eliminate_zeros()
gene_ids = np.array([vocab[g] for g in symbols[cols]])

print(">>> Scaling counts as scGPT-spatial does", flush=True)
# scgpt_spatial.tasks.cell_emb (commit f9442d7) divides the counts by the mean
# nonzero count of the dataset, then each gene by its mean from
# all_dict_mean_std.csv (genes missing there: their mean nonzero value in this
# dataset) before binning. Upstream computes both per call; doing it once here
# over the whole dataset makes the chunking below exact. The upstream package
# itself can't be used: it needs flash-attn 1.x and np.float.
x = x / x.data.mean()
x = x.tocsc()
divisors = np.ones(len(cols))
for k, gene_id in enumerate(gene_ids):
    if gene_id in gene_means.index:
        divisors[k] = gene_means.loc[gene_id]
    else:
        values = x.data[x.indptr[k]:x.indptr[k + 1]]
        if len(values):
            divisors[k] = values.mean()
x = (x @ sp.diags(1 / divisors)).tocsr()

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cpu":
    print("WARNING: no CUDA device found, scGPT-spatial will be slow", flush=True)

# binning fails on cells without any counts in the used genes
nonempty = np.flatnonzero(np.diff(x.indptr) > 0)
if len(nonempty) < adata.n_obs:
    print(f"WARNING: {adata.n_obs - len(nonempty)} cells have no counts in the used genes; their embedding is zero", flush=True)
embedding = None
var = pd.DataFrame({"feature_name": symbols[cols]}, index=symbols[cols])
for start in range(0, len(nonempty), par["chunk_size"]):
    rows = nonempty[start:start + par["chunk_size"]]
    print(f">>> Embedding cells {start}-{start + len(rows)} of {len(nonempty)}", flush=True)
    chunk = scgpt.tasks.embed_data(
        ad.AnnData(X=x[rows], var=var),
        model_dir=model_dir,
        gene_col="feature_name",
        max_length=par["max_length"],
        batch_size=par["batch_size"],
        device=device,
        use_fast_transformer=False,
        # return_new_adata=True builds AnnData(..., dtype=...), which anndata >= 0.12
        # no longer accepts; with False the embedding is put in obsm['X_scGPT']
        return_new_adata=False,
    )
    chunk_emb = np.asarray(chunk.obsm["X_scGPT"])
    if embedding is None:
        embedding = np.zeros((adata.n_obs, chunk_emb.shape[1]), dtype=np.float32)
    embedding[rows] = chunk_emb

print(">>> Writing output", flush=True)
write_embedding(adata, embedding, meta["name"], par["output"])
