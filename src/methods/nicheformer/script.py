import os
import sys
import tempfile
import urllib.request

import anndata as ad
import numpy as np
import scipy.sparse as sp
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForMaskedLM

## VIASH START
par = {
    "input": "resources_test/task_spatial_foundation_models/combat/dataset.anndata.zarr",
    "output": "output.anndata.zarr",
    "assay": "10x transcription profiling",
    "batch_size": 32,
}
meta = {"name": "nicheformer", "resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from embedder_io import read_dataset, require_human, require_var, write_embedding  # noqa: E402

HF_REPO = "theislab/Nicheformer"
HF_REVISION = "0ba4ba162f9ad3d6c8b713761954c31be2fa69ed"
# the technology mean of dissociated data is only in the GitHub repo
GITHUB_REVISION = "485cadbc5caa15119adfd54228f8a8af835fcabc"
MEAN_URL = (
    f"https://raw.githubusercontent.com/theislab/nicheformer/{GITHUB_REVISION}"
    "/data/model_means/dissociated_mean_script.npy"
)

# Token ids from the model's tokenizer (tokenization_nicheformer.py)
PAD, SPECIE_HUMAN, MODALITY_DISSOCIATED, GENE_OFFSET = 1, 5, 3, 30
ASSAYS = {
    "10x 5' v2": 10, "10x 3' v3": 11, "10x 3' v2": 12, "10x 5' v1": 13, "10x 3' v1": 14,
    "10x 3' transcription profiling": 15, "10x transcription profiling": 15,
    "10x 5' transcription profiling": 16, "CITE-seq": 17, "Smart-seq v4": 18,
}
CONTEXT_LENGTH = 1500

print(">>> Reading input", flush=True)
adata = read_dataset(par["input"])
require_human(adata, "Nicheformer")  # mouse genes would need ortholog mapping
require_var(adata, "feature_id", "Nicheformer")

print(">>> Getting model files", flush=True)
model_genes = ad.read_h5ad(hf_hub_download(HF_REPO, "model.h5ad", revision=HF_REVISION)).var_names
temp = tempfile.TemporaryDirectory()
mean_path = os.path.join(temp.name, "dissociated_mean_script.npy")
urllib.request.urlretrieve(MEAN_URL, mean_path)
# Processed as in the authors' tokenization notebooks: NaN -> 0, round half up, 0 -> 1
tech_mean = np.floor(np.nan_to_num(np.load(mean_path)) + 0.5)
tech_mean[tech_mean == 0] = 1
assert len(tech_mean) == len(model_genes)

print(">>> Tokenizing", flush=True)
# Align to the model's genes (the token of gene i is i + 30); missing genes are 0
gene_index = {gene: i for i, gene in enumerate(model_genes)}
gene_ids = adata.var["feature_id"].astype(str).str.replace(r"\.\d+$", "", regex=True).to_numpy()
src, dst, seen = [], [], set()
for j, gene in enumerate(gene_ids):
    if gene in gene_index and gene not in seen:
        src.append(j)
        dst.append(gene_index[gene])
        seen.add(gene)
print(f"{len(dst)} of {len(model_genes)} model genes found in the dataset", flush=True)
mapping = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(adata.n_vars, len(model_genes)))
x = (sp.csr_matrix(adata.X, dtype=np.float64) @ mapping).tocsr()
# size factor normalisation to 10,000 counts over the model's genes, then divide
# by the technology mean, and rank the expressed genes (no log)
totals = np.asarray(x.sum(axis=1)).ravel()
totals[totals == 0] = 1
x = (sp.diags(1e4 / totals) @ x @ sp.diags(1 / tech_mean)).tocsr()
x.eliminate_zeros()

# The assay of each cell from obs['assay'] (CELLxGENE labels, which Nicheformer's
# assay tokens use); --assay for cells without one or with an assay Nicheformer
# doesn't know
fallback = ASSAYS[par["assay"]]
if "assay" in adata.obs:
    cell_assays = adata.obs["assay"].astype(str).to_numpy()
    assay_tokens = np.array([ASSAYS.get(a, fallback) for a in cell_assays])
    unknown = sorted({a for a in cell_assays if a not in ASSAYS})
    if unknown:
        print(f"Assays without a Nicheformer token, using '{par['assay']}': {unknown}", flush=True)
else:
    print(f"No obs['assay'], using '{par['assay']}' for all cells", flush=True)
    assay_tokens = np.full(adata.n_obs, fallback)
n_genes = CONTEXT_LENGTH - 3
tokens = np.full((adata.n_obs, CONTEXT_LENGTH), PAD, dtype=np.int64)
tokens[:, 0] = SPECIE_HUMAN
tokens[:, 1] = assay_tokens
tokens[:, 2] = MODALITY_DISSOCIATED
for i in range(adata.n_obs):
    start, stop = x.indptr[i], x.indptr[i + 1]
    order = np.argsort(-x.data[start:stop], kind="stable")[:n_genes]
    genes = x.indices[start:stop][order] + GENE_OFFSET
    tokens[i, 3:3 + len(genes)] = genes

print(">>> Loading model", flush=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cpu":
    print("WARNING: no CUDA device found, Nicheformer will be slow", flush=True)
model = AutoModelForMaskedLM.from_pretrained(HF_REPO, revision=HF_REVISION, trust_remote_code=True)
model = model.to(device).eval()

print(">>> Embedding cells", flush=True)
embedding = np.zeros((adata.n_obs, model.config.dim_model), dtype=np.float32)
with torch.no_grad():
    for start in range(0, adata.n_obs, par["batch_size"]):
        batch = torch.from_numpy(tokens[start:start + par["batch_size"]]).to(device)
        # the model's own pooling: last layer, context tokens dropped, mean over
        # the remaining positions
        emb = model.get_embeddings(input_ids=batch, attention_mask=batch != PAD)
        embedding[start:start + len(batch)] = emb.float().cpu().numpy()

print(">>> Writing output", flush=True)
write_embedding(adata, embedding, meta["name"], par["output"])
