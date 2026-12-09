import sys

import numpy as np
import scipy.sparse as sp
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

## VIASH START
par = {
    "input": "resources_test/task_spatial_foundation_models/combat/dataset.anndata.zarr",
    "output": "output.anndata.zarr",
    "model_name": "C2S-Scale-Gemma-2-2B",
    "n_genes": 200,
    "batch_size": 16,
}
meta = {"name": "c2s_scale", "resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from embedder_io import read_dataset, require_human, require_var, write_embedding  # noqa: E402

HF_REVISIONS = {
    "C2S-Scale-Gemma-2-2B": "5ddf28b8f1c81b7ab7a9be192924da82b6c5d512",
    "C2S-Pythia-410m-cell-type-prediction": "122c0ad022342f070549ebb37f3840fc08325cc0",
}
# Prompt template 0 of cell2sentence's cell type prediction prompts
# (prompts/single_cell_cell_type_prediction_prompts.json); the package draws one
# of 15 templates per cell at random, which adds noise to embeddings
TEMPLATE = (
    "The following is a list of {num_genes} gene names ordered by descending expression level "
    "in a {organism} cell. Your task is to give the cell type which this cell belongs to based "
    "on its gene expression.\nCell sentence: {cell_sentence}.\nThe cell type corresponding to these genes is:"
)

print(">>> Reading input", flush=True)
adata = read_dataset(par["input"])
require_human(adata, "C2S-Scale")
require_var(adata, "feature_name", "C2S-Scale")

print(">>> Building cell sentences", flush=True)
# As cell2sentence: the expressed genes of each cell, by descending expression,
# upper-case symbols, cut to the top n_genes. Ranking raw counts gives the same
# order as ranking normalised log counts. Duplicate symbols are dropped first,
# since they corrupt cell2sentence's own gene lookup.
symbols = adata.var["feature_name"].astype(str).str.upper().to_numpy()
_, first = np.unique(symbols, return_index=True)
first = np.sort(first)
x = sp.csr_matrix(adata.X[:, first])
x.eliminate_zeros()
names = symbols[first]
prompts = []
for i in range(adata.n_obs):
    lo, hi = x.indptr[i], x.indptr[i + 1]
    order = np.argsort(-x.data[lo:hi], kind="stable")[: par["n_genes"]]
    prompts.append(TEMPLATE.format(
        num_genes=par["n_genes"],
        organism="Homo sapiens",
        cell_sentence=" ".join(names[x.indices[lo:hi][order]]),
    ))

print(f">>> Loading {par['model_name']}", flush=True)
model_dir = snapshot_download(
    f"vandijklab/{par['model_name']}",
    revision=HF_REVISIONS[par["model_name"]],
    # skip optimizer and trainer state stored in some repos
    allow_patterns=["*.json", "*.safetensors", "tokenizer.model"],
)
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32
if device == "cpu":
    print("WARNING: no CUDA device found, C2S-Scale will be very slow", flush=True)
tokenizer = AutoTokenizer.from_pretrained(model_dir)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
# The base model without the language model head: cell2sentence's embedding is
# the last hidden state, and the head would compute logits for every position.
# Eager attention applies Gemma-2's attention logit soft-capping.
model = AutoModel.from_pretrained(model_dir, torch_dtype=dtype, attn_implementation="eager")
model = model.to(device).eval()

print(">>> Embedding cells", flush=True)
embedding = np.zeros((adata.n_obs, model.config.hidden_size), dtype=np.float32)
# sort by length so that batches need little padding
order = np.argsort([len(p) for p in prompts], kind="stable")
with torch.inference_mode():
    for start in range(0, adata.n_obs, par["batch_size"]):
        rows = order[start:start + par["batch_size"]]
        tokens = tokenizer([prompts[i] for i in rows], padding=True, return_tensors="pt").to(device)
        hidden = model(**tokens).last_hidden_state
        # cell2sentence averages the last hidden state over the sequence; mask the
        # padding so that a cell's embedding does not depend on its batch
        mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        embedding[rows] = pooled.float().cpu().numpy()
        if start // par["batch_size"] % 50 == 0:
            print(f"Embedded {start + len(rows)} of {adata.n_obs} cells", flush=True)

print(">>> Writing output", flush=True)
write_embedding(adata, embedding, meta["name"], par["output"])
