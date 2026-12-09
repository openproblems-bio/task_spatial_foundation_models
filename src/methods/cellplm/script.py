import sys

import numpy as np
import torch
from CellPLM.pipeline.cell_embedding import CellEmbeddingPipeline
from CellPLM.utils import set_seed

## VIASH START
par = {
    "input": "resources_test/task_spatial_foundation_models/combat/dataset.anndata.zarr",
    "output": "output.anndata.zarr",
    "model_name": "20231027_85M",
    "model": "cellplm-ckpt.zip",
    "batch_size": 1000,
}
meta = {"name": "cellplm", "resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from embedder_io import read_dataset, require_human, require_var, unpack_model, write_embedding  # noqa: E402

set_seed(24)

print(">>> Reading input", flush=True)
adata = read_dataset(par["input"])
require_human(adata, "CellPLM")
require_var(adata, "feature_id", "CellPLM")

print(">>> Getting model", flush=True)
model_dir, model_temp = unpack_model(par["model"])

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cpu":
    print("WARNING: no CUDA device found, CellPLM will be slow", flush=True)

# CellPLM's gene set is Ensembl IDs without version
x = adata.copy()
x.var_names = x.var["feature_id"].astype(str).str.replace(r"\.\d+$", "", regex=True).to_numpy()
x.var_names_make_unique()

print(">>> Embedding cells", flush=True)
pipeline = CellEmbeddingPipeline(pretrain_prefix=par["model_name"], pretrain_directory=model_dir)
# without a batch size CellPLM embeds the whole dataset in one forward pass;
# it restores the input order itself
embedding = pipeline.predict(
    x, inference_config={"batch_size": par["batch_size"]}, device=device
).cpu().numpy()

print(">>> Writing output", flush=True)
write_embedding(adata, embedding, meta["name"], par["output"])
