import os
import sys
import tempfile

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from safetensors.torch import load_file
from torch import nn

## VIASH START
par = {
    "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
    "output": "output.anndata.zarr",
    "model": None,
    "batch_size": None,
}
meta = {"name": "state", "resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from embedder_io import read_dataset, require_human, require_var, unpack_model, write_embedding  # noqa: E402

from state.emb.inference import Inference  # noqa: E402
from state.emb.nn.model import StateEmbeddingModel  # noqa: E402
from state.emb.utils import get_embedding_cfg, get_precision_config  # noqa: E402

# model.safetensors at this revision was converted from se600m_epoch16.ckpt (see
# its metadata), the checkpoint `state emb transform` uses. Loading it directly
# avoids downloading the 11.5 GB .ckpt, which also carries optimizer state.
HF_REPO = "arcinstitute/SE-600M"
HF_REVISION = "5a9a80f44f7ce32ce57059933ef0d735d7c10ce5"  # 2026-02-24
MODEL_FILES = ["config.yaml", "model.safetensors", "protein_embeddings.pt"]

# SE samples genes when building cell sentences
torch.manual_seed(0)
np.random.seed(0)

print(">>> Reading input", flush=True)
adata = read_dataset(par["input"])
require_human(adata, "State")
require_var(adata, "feature_name", "State")

print(">>> Getting model", flush=True)
if par["model"] is not None:
    model_dir, model_temp = unpack_model(par["model"])
else:
    model_temp = tempfile.TemporaryDirectory()
    model_dir = model_temp.name
    for filename in MODEL_FILES:
        hf_hub_download(HF_REPO, filename, revision=HF_REVISION, local_dir=model_dir)
print(f"Model files: {os.listdir(model_dir)}", flush=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
precision = get_precision_config(device_type=device.type)
if device.type == "cpu":
    print("WARNING: no CUDA device found, State will be very slow", flush=True)

# Build the model the way state.emb.train.trainer does, then mirror
# Inference.load_model: cast to inference precision and set the gene (protein)
# embeddings from protein_embeddings.pt
cfg = OmegaConf.load(os.path.join(model_dir, "config.yaml"))
emb_cfg = get_embedding_cfg(cfg)
model = StateEmbeddingModel(
    token_dim=emb_cfg.size,
    d_model=cfg.model.emsize,
    nhead=cfg.model.nhead,
    d_hid=cfg.model.d_hid,
    nlayers=cfg.model.nlayers,
    output_dim=cfg.model.output_dim,
    dropout=0.0,
    compiled=False,
    max_lr=cfg.optimizer.max_lr,
    emb_size=emb_cfg.size,
    cfg=cfg,
)
state_dict = load_file(os.path.join(model_dir, "model.safetensors"))
state_dict.pop("pe_embedding.weight")  # replaced by protein_embeddings.pt below
missing, unexpected = model.load_state_dict(state_dict, strict=False)
assert not missing and not unexpected, f"Weights don't match: missing={missing}, unexpected={unexpected}"

protein_embeds = torch.load(
    os.path.join(model_dir, "protein_embeddings.pt"), weights_only=False, map_location="cpu"
)
model = model.to(precision)
model.pe_embedding = nn.Embedding.from_pretrained(torch.vstack(list(protein_embeds.values())))
model.pe_embedding.to(dtype=precision)
model.binary_decoder.requires_grad = False
model = model.to(device).eval()

inferer = Inference(cfg=cfg, protein_embeds=protein_embeds)
inferer.model = model

print(">>> Preparing input", flush=True)
# SE matches genes by symbol and detects raw counts itself (log1p + read depth)
work_dir = tempfile.TemporaryDirectory()
input_path = os.path.join(work_dir.name, "input.h5ad")
symbols = adata.var["feature_name"].astype(str).to_numpy()
state_input = ad.AnnData(
    X=sp.csr_matrix(adata.X, dtype=np.float32),
    obs=pd.DataFrame(index=adata.obs_names),
    var=pd.DataFrame({"gene_name": symbols}, index=symbols),
)
state_input.var_names_make_unique()
state_input.write_h5ad(input_path)
n_known = np.isin(symbols, list(protein_embeds)).sum()
print(f"{n_known} of {len(symbols)} genes have a protein embedding", flush=True)

print(">>> Embedding cells", flush=True)
embedding = inferer.encode_adata(
    input_adata_path=input_path,
    output_adata_path=None,
    batch_size=par["batch_size"],
)

print(">>> Writing output", flush=True)
write_embedding(adata, embedding, meta["name"], par["output"])
work_dir.cleanup()
