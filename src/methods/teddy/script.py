import json
import os
import sys

import numpy as np
import scipy.sparse as sp
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

## VIASH START
par = {
    "input": "resources_test/task_spatial_foundation_models/combat/dataset.anndata.zarr",
    "output": "output.anndata.zarr",
    "model_name": "400M",
    "pooling": "all_positions",
    "batch_size": 8,
}
meta = {"name": "teddy", "resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from embedder_io import read_dataset, require_human, require_var, write_embedding  # noqa: E402

# TEDDY's code (a clone of the HF repo without weights) provides the model class
TEDDY_DIR = os.environ.get("TEDDY_DIR", "/opt/TEDDY")
sys.path.insert(0, TEDDY_DIR)
from teddy.models.teddy_g.model import TeddyGConfig, TeddyGModel  # noqa: E402

HF_REPO = "Merck/TEDDY"
HF_REVISION = "8c880aa67674042ccdc254bccb5de081092a48bf"
MAX_LENGTH = 2048

torch.manual_seed(0)

print(">>> Reading input", flush=True)
adata = read_dataset(par["input"])
require_human(adata, "TEDDY")
require_var(adata, "feature_id", "TEDDY")

print(f">>> Loading TEDDY-G {par['model_name']}", flush=True)
subfolder = f"teddy/models/teddy_g/{par['model_name']}"
files = {
    name: hf_hub_download(HF_REPO, f"{subfolder}/{name}", revision=HF_REVISION)
    for name in ["config.json", "model.safetensors", "vocab.txt", "added_tokens.json"]
}
with open(files["config.json"]) as f:
    config = TeddyGConfig(**json.load(f))
model = TeddyGModel(config)
model.load_state_dict(load_file(files["model.safetensors"]), strict=True)
model.return_all_embs = True
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cpu":
    print("WARNING: no CUDA device found, TEDDY will be slow", flush=True)
model = model.to(device).eval()

with open(files["vocab.txt"]) as f:
    vocab = {line.strip(): i for i, line in enumerate(f)}  # line number = token id
with open(files["added_tokens.json"]) as f:
    pad_token = json.load(f)["<pad>"]
with open(os.path.join(TEDDY_DIR, "teddy/data_processing/utils/medians/data/teddy_gene_medians.json")) as f:
    gene_medians = json.load(f)

print(">>> Tokenizing", flush=True)
# As TEDDY's preprocessing and tokenisation (preprocess.py, tokenization.py):
# normalise each cell to 10,000 counts over all genes, divide each gene by its
# median (1 if unknown), keep vocabulary genes and rank the top 2048 expressed
# ones. There is no CLS token and no log.
gene_ids = adata.var["feature_id"].astype(str).str.replace(r"\.\d+$", "", regex=True).to_numpy()
x = sp.csr_matrix(adata.X, dtype=np.float64)
totals = np.asarray(x.sum(axis=1)).ravel()
totals[totals == 0] = 1
factors = np.array([1.0 / gene_medians.get(g, 1.0) for g in gene_ids])
x = (sp.diags(1e4 / totals) @ x @ sp.diags(factors)).tocsr()
_, first = np.unique(gene_ids, return_index=True)
cols = np.array(sorted(j for j in first if gene_ids[j] in vocab))
print(f"{len(cols)} of {adata.n_vars} genes are in the TEDDY vocabulary", flush=True)
x = x[:, cols].tocsr()
x.eliminate_zeros()
gene_tokens = np.array([vocab[g] for g in gene_ids[cols]], dtype=np.int64)

empty = np.diff(x.indptr) == 0
if empty.any():
    # every position would be masked, which gives NaN
    print(f"WARNING: {empty.sum()} cells express no vocabulary genes; their embedding is zero", flush=True)

print(">>> Embedding cells", flush=True)
embedding = np.zeros((adata.n_obs, config.d_model), dtype=np.float32)
keep = np.flatnonzero(~empty)
with torch.no_grad():
    for start in range(0, len(keep), par["batch_size"]):
        rows = keep[start:start + par["batch_size"]]
        # padded to the full length, as in the upstream tutorial
        gene_ids_batch = np.full((len(rows), MAX_LENGTH), pad_token, dtype=np.int64)
        for k, i in enumerate(rows):
            lo, hi = x.indptr[i], x.indptr[i + 1]
            order = np.argsort(-x.data[lo:hi], kind="stable")[:MAX_LENGTH]
            tokens = gene_tokens[x.indices[lo:hi][order]]
            gene_ids_batch[k, : len(tokens)] = tokens
        gene_ids_batch = torch.from_numpy(gene_ids_batch).to(device)
        mask = gene_ids_batch != pad_token
        out = model(
            gene_ids=gene_ids_batch,
            attention_mask=mask,
            # a boolean empty mask: without it the model concatenates a float
            # tensor with the padding mask and padding is not masked on some
            # backends
            annotation_attention_mask=torch.ones((len(rows), 0), dtype=torch.bool, device=device),
        )
        hidden = out["all_embs"]
        if par["pooling"] == "all_positions":
            # mean over all 2048 positions, as in the upstream tutorial
            pooled = hidden.mean(dim=1)
        else:
            weights = mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1)
        embedding[rows] = pooled.float().cpu().numpy()

print(">>> Writing output", flush=True)
write_embedding(adata, embedding, meta["name"], par["output"])
