import sys
import zlib

import anndata as ad
import numpy as np
import pandas as pd
import torch
from pulsar.model import PULSAR

## VIASH START
par = {
    "input_dataset": "resources_test/task_spatial_foundation_models/combat/dataset.anndata.zarr",
    "input_embedding": "embedding_uce.anndata.zarr",
    "output": "output.anndata.zarr",
    "n_cells": 1024,
    "seed": 0,
}
meta = {"name": "pulsar", "resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from exit_codes import exit_non_applicable  # noqa: E402

HF_REPO = "KuanP/PULSAR-pbmc"
HF_REVISION = "b136e3fdc240a9d9e4fa0d3c95b94c9d214d66c3"
UCE_DIM = 1280

print(">> Read input", flush=True)
dataset = ad.read_zarr(par["input_dataset"])
embedding = ad.read_zarr(par["input_embedding"])
assert (embedding.obs_names == dataset.obs_names).all(), "the cells of the embedding and the dataset differ"

# PULSAR was pretrained on UCE cell embeddings, so it only applies to them
X = np.asarray(embedding.obsm["X_emb"], dtype=np.float32)
if embedding.uns["method_id"] != "uce" or X.shape[1] != UCE_DIM:
    exit_non_applicable(
        f"PULSAR needs UCE cell embeddings ({UCE_DIM} dimensions), not '{embedding.uns['method_id']}' "
        f"({X.shape[1]} dimensions)"
    )

print(">> Load PULSAR", flush=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
# bf16 on GPU as in the upstream notebooks; fp32 on CPU
dtype = torch.bfloat16 if device == "cuda" else torch.float32
model = PULSAR.from_pretrained(HF_REPO, revision=HF_REVISION).to(device=device, dtype=dtype).eval()

print(">> Embed each sample", flush=True)
# PULSAR reads a fixed-size set of cells per donor: n_cells are drawn, with
# replacement only if the sample has fewer (upstream draws with a global seed,
# so a donor's draw depends on the other donors; here each sample has its own)
codes, samples = pd.factorize(dataset.obs["sample_id"].astype(str), sort=True)
sample_embeddings = []
with torch.no_grad():
    for k, sample in enumerate(samples):
        cells = np.flatnonzero(codes == k)
        rng = np.random.default_rng([par["seed"], zlib.crc32(sample.encode())])
        draw = rng.choice(cells, par["n_cells"], replace=len(cells) < par["n_cells"])
        x = torch.from_numpy(X[draw][None]).to(device=device, dtype=dtype)
        # the donor embedding is the CLS token of the encoder output
        sample_embeddings.append(model(x)[0][0, 0].float().cpu().numpy())
        if len(cells) < par["n_cells"]:
            print(f"Sample {sample}: {len(cells)} cells, drawn with replacement", flush=True)
sample_embeddings = np.stack(sample_embeddings).astype(np.float64)
print(f"{len(samples)} samples, {sample_embeddings.shape[1]} dimensions", flush=True)

print(">> Write output", flush=True)
output = ad.AnnData(
    obs=pd.DataFrame(index=pd.Index(samples)),
    obsm={"X_emb": sample_embeddings},
    uns={
        "dataset_id": embedding.uns["dataset_id"],
        "normalization_id": embedding.uns["normalization_id"],
        "method_id": embedding.uns["method_id"],
        "aggregation_id": meta["name"],
    },
)
print(output, flush=True)
output.write_zarr(par["output"])
