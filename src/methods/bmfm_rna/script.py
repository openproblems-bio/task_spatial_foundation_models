import os
import sys
import tempfile

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from huggingface_hub import snapshot_download

from bmfm_targets import config
from bmfm_targets.tasks import task_utils
from bmfm_targets.tokenization import load_tokenizer
from bmfm_targets.training.data_module import DataModule

## VIASH START
par = {
    "input": "resources_test/task_spatial_foundation_models/combat/dataset.anndata.zarr",
    "output": "output.anndata.zarr",
    "model_name": "biomed.rna.bert.110m.wced.multitask.v1",
    "max_length": 1024,
    "batch_size": 16,
}
meta = {"name": "bmfm_rna", "resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from embedder_io import read_dataset, require_human, require_var, write_embedding  # noqa: E402

HF_REVISIONS = {
    "biomed.rna.bert.110m.wced.multitask.v1": "b410892956d12b4b0d915af3ab08267215aae8b4",
    "biomed.rna.bert.110m.mlm.multitask.v1": "0eba1f10fad32b8024384249d2805f1eec745109",
}

print(">>> Reading input", flush=True)
adata = read_dataset(par["input"])
require_human(adata, "BMFM-RNA")
require_var(adata, "feature_name", "BMFM-RNA")

print(f">>> Getting {par['model_name']}", flush=True)
model_dir = snapshot_download(f"ibm-research/{par['model_name']}", revision=HF_REVISIONS[par["model_name"]])
checkpoint = next(os.path.join(model_dir, f) for f in os.listdir(model_dir) if f.endswith(".ckpt"))

# Genes are matched by symbol on var_names; keep the first of duplicates.
# Cells get unique positional names: BMFM looks cells up by name and drops cells
# without counts in its genes, so the output is put back in order by name.
symbols = adata.var["feature_name"].astype(str).to_numpy()
_, first = np.unique(symbols, return_index=True)
first = np.sort(first)
bmfm_input = ad.AnnData(
    X=sp.csr_matrix(adata.X[:, first], dtype=np.float32),  # BMFM reads indptr, so CSR
    obs=pd.DataFrame(index=[str(i) for i in range(adata.n_obs)]),
    var=pd.DataFrame(index=symbols[first]),
)

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cpu":
    print("WARNING: no CUDA device found, BMFM-RNA will be slow", flush=True)

print(">>> Embedding cells", flush=True)
# The steps of bmfm_targets.inference (commit 0917a95), done here to fix three
# things: it prefers MPS over CUDA, it never uses mixed precision on GPU (its
# check compares a string with a list), and it fails when cells were dropped.
# It also uses all GPUs (DDP, which reorders cells); devices=1 prevents that.
work_dir = tempfile.TemporaryDirectory()
tokenizer = load_tokenizer(os.path.dirname(checkpoint))
ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
fields = ckpt["hyper_parameters"]["model_config"].fields
del ckpt
data_module = DataModule(
    tokenizer=tokenizer,
    fields=fields,
    label_columns=[],
    batch_size=par["batch_size"],
    max_length=par["max_length"],
    dataset_kwargs={"processed_data_source": bmfm_input},
    limit_genes="protein_coding",
    mlm=False,
    data_dir=None,
    transform_datasets=False,
    log_normalize_transform=True,
)
data_module.setup("predict")
task_config = config.PredictTaskConfig(
    checkpoint=checkpoint,
    output_embeddings=True,
    output_predictions=True,
    accelerator="gpu" if device == "cuda" else "cpu",
    devices=1,
    precision="16-mixed" if device == "cuda" else "32",
    default_root_dir=work_dir.name,
    enable_progress_bar=False,
    enable_model_summary=False,
    callbacks=[],
)
trainer = task_utils.make_trainer_for_task(task_config)
module = task_utils.instantiate_module_from_checkpoint(task_config, data_module, trainer_config=None)
# the raw CLS token, as the authors recommend for zero-shot embeddings
module.trainer_config.pooling_method = "first_token"
results = task_utils.predict(trainer, module, data_module)

cell_idx = np.asarray(results["cell_name"]).astype(int)
assert len(np.unique(cell_idx)) == len(cell_idx), "BMFM-RNA returned duplicate cells"
dropped = adata.n_obs - len(cell_idx)
if dropped:
    print(f"WARNING: BMFM-RNA dropped {dropped} cells without counts in its genes; their embedding is zero", flush=True)
emb = np.asarray(results["embeddings"], dtype=np.float32)
embedding = np.zeros((adata.n_obs, emb.shape[1]), dtype=np.float32)
embedding[cell_idx] = emb

print(">>> Writing output", flush=True)
write_embedding(adata, embedding, meta["name"], par["output"])
work_dir.cleanup()
