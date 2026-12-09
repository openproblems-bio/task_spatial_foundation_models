import sys

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from huggingface_hub import hf_hub_download
from stack.model_loading import load_model_from_checkpoint

## VIASH START
par = {
    "input": "resources_test/task_spatial_foundation_models/combat/dataset.anndata.zarr",
    "output": "output.anndata.zarr",
    "batch_size": 8,
}
meta = {"name": "stack", "resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from embedder_io import read_dataset, require_human, require_var, write_embedding  # noqa: E402

HF_REPO = "arcinstitute/Stack-Large"
HF_REVISION = "6e1f352e8cc7f8718c74fe1d20b95c42e0942d9b"

print(">>> Reading input", flush=True)
adata = read_dataset(par["input"])
require_human(adata, "Stack")
require_var(adata, "feature_name", "Stack")

print(">>> Loading model", flush=True)
checkpoint = hf_hub_download(HF_REPO, "bc_large.ckpt", revision=HF_REVISION)
gene_list = hf_hub_download(HF_REPO, "basecount_1000per_15000max.pkl", revision=HF_REVISION)
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cpu":
    print("WARNING: no CUDA device found, Stack will be slow", flush=True)
model = load_model_from_checkpoint(checkpoint, model_class="scShiftAttentionModel", device=device)
model.eval()

# Stack matches genes by upper-case symbol and fills missing ones with zeros;
# keep the first of duplicate symbols
symbols = adata.var["feature_name"].astype(str).str.upper().to_numpy()
_, first = np.unique(symbols, return_index=True)
first = np.sort(first)
counts = sp.csr_matrix(adata.X[:, first], dtype=np.float32)
# a plain object index: Stack calls np.char.upper on it, which fails on pandas 3's
# string dtype
var = pd.DataFrame(index=pd.Index(symbols[first].astype(object), dtype=object))

print(">>> Embedding cells, one sample at a time", flush=True)
# Stack embeds sets of 256 cells in context. As recommended by its authors,
# each set holds cells of one biological sample: the cells of a sample are
# shuffled (seeded) and split into consecutive sets; the last set is filled
# up with resampled cells of the same sample and the output truncated.
codes, samples = pd.factorize(adata.obs["sample_id"].astype(str), sort=True)
rng = np.random.default_rng(0)
embedding = None
for k, sample in enumerate(samples):
    cells = rng.permutation(np.flatnonzero(codes == k))
    sample_adata = ad.AnnData(X=counts[cells], var=var)
    with torch.no_grad():  # get_latent_representation itself does not disable gradients
        sample_emb, _ = model.get_latent_representation(
            sample_adata,
            gene_list,
            batch_size=par["batch_size"],
            show_progress=False,
            num_workers=0,
            filter_organism=False,
            random_state=0,
        )
    assert sample_emb.shape[0] == len(cells), f"Stack returned {sample_emb.shape[0]} embeddings for {len(cells)} cells"
    if embedding is None:
        embedding = np.zeros((adata.n_obs, sample_emb.shape[1]), dtype=np.float32)
    embedding[cells] = sample_emb
    print(f"Sample {k + 1}/{len(samples)} ({sample}): {len(cells)} cells", flush=True)

print(">>> Writing output", flush=True)
write_embedding(adata, embedding, meta["name"], par["output"])
