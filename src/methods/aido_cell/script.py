import sys
from importlib import resources

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

## VIASH START
par = {
    "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
    "output": "output.anndata.zarr",
    "model_name": "GB.Cell-100M",
    "batch_size": 8,
}
meta = {"name": "aido_cell", "resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from embedder_io import read_dataset, require_human, require_var, write_embedding  # noqa: E402

from gb_cell.models import CellFoundationConfig, CellFoundationModel, modeling_cellfoundation  # noqa: E402
from gb_cell.utils.preprocessing import preprocess_counts  # noqa: E402

# The AIDO.Cell repos were renamed to GB.Cell; pin each one
HF_REVISIONS = {
    "GB.Cell-3M": "51746b2deda493d4d520cb51cb7b43fcd8de94c7",
    "GB.Cell-10M": "8eee3266ff1a6a6e548fe0236b7c35c2d6fa1443",
    "GB.Cell-100M": "a983b388e1025860f2c413ecef60e76078253c24",
}

# The forward pass builds a [batch, 1, 19266, 19266] float attention mask (~1.5 GB
# per cell) that no attention layer reads: the flash-attn and SDPA paths both
# assume no padding. Replace it with a tiny one so realistic batch sizes fit.
modeling_cellfoundation.bert_extended_attention_mask = lambda mask: torch.zeros(
    (mask.shape[0], 1, 1, 1), dtype=torch.bool, device=mask.device
)

print(">>> Reading input", flush=True)
adata = read_dataset(par["input"])
require_human(adata, "AIDO.Cell")
require_var(adata, "feature_name", "AIDO.Cell")

print(">>> Aligning genes to the AIDO.Cell vocabulary", flush=True)
# Same result as gb_cell.utils.align_adata (vocabulary order, missing genes zero),
# but sparse and by column index: align_adata densifies the missing genes and
# joins on obs_names.
gene_list = resources.files("gb_cell") / "models/gene_lists/OS_scRNA_gene_index.19264.tsv"
vocab = pd.read_csv(gene_list, sep="\t")["gene_name"].astype(str).to_numpy()
vocab_index = {gene: i for i, gene in enumerate(vocab)}
symbols = adata.var["feature_name"].astype(str).to_numpy()
src, dst, seen = [], [], set()
for j, gene in enumerate(symbols):
    if gene in vocab_index and gene not in seen:  # keep the first of duplicate symbols
        src.append(j)
        dst.append(vocab_index[gene])
        seen.add(gene)
print(f"{len(src)} of {len(vocab)} vocabulary genes found in the dataset", flush=True)
mapping = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(adata.n_vars, len(vocab)))
counts = (sp.csr_matrix(adata.X, dtype=np.float32) @ mapping).tocsr()
gene_mask = np.zeros(len(vocab), dtype=np.float32)
gene_mask[dst] = 1

totals = np.asarray(counts.sum(axis=1)).ravel()
empty = totals == 0
if empty.any():
    # preprocess_counts divides by the total, which would give NaN embeddings
    print(f"WARNING: {empty.sum()} cells have no counts in the vocabulary; their embedding is zero", flush=True)

print(f">>> Loading {par['model_name']}", flush=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
repo = f"genbio-ai/{par['model_name']}"
revision = HF_REVISIONS[par["model_name"]]
config = CellFoundationConfig.from_pretrained(repo, revision=revision)
model = CellFoundationModel.from_pretrained(repo, config=config, revision=revision).to(device)
if device == "cuda":
    # preprocess_counts casts its output to bf16 on CUDA, as upstream's embed.py
    model = model.to(torch.bfloat16)
else:
    print("WARNING: no CUDA device found, AIDO.Cell will be very slow", flush=True)
model.eval()

print(">>> Embedding cells", flush=True)
# attention mask: the dataset's vocabulary genes plus the two depth tokens
token_mask = torch.from_numpy(np.concatenate([gene_mask, [1, 1]])).to(device)
embedding = np.zeros((adata.n_obs, config.hidden_size), dtype=np.float32)
keep = np.flatnonzero(~empty)
with torch.no_grad():
    for start in range(0, len(keep), par["batch_size"]):
        rows = keep[start:start + par["batch_size"]]
        x = preprocess_counts(counts[rows].toarray(), device=device)
        mask = token_mask.unsqueeze(0).repeat(len(rows), 1)
        hidden = model(input_ids=x, attention_mask=mask).last_hidden_state
        # masked mean over gene and depth tokens, as upstream's embed.py
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1)
        embedding[rows] = pooled.float().cpu().numpy()
        if start // par["batch_size"] % 50 == 0:
            print(f"Embedded {min(start + len(rows), len(keep))} of {len(keep)} cells", flush=True)

print(">>> Writing output", flush=True)
write_embedding(adata, embedding, meta["name"], par["output"])
