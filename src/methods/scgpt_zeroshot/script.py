import anndata as ad
import numpy as np
import pandas as pd
import os
import sys
import warnings

## VIASH START
par = {
  "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
  "output": "output.anndata.zarr",
  "model_dir": "",
  "batch_size": 64,
  "max_seq_len": 1200,
}
meta = {
  "name": "scgpt_zeroshot",
}
## VIASH END

import torch
import scanpy as sc
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Read input dataset
# ---------------------------------------------------------------------------
print(">> Read input dataset", flush=True)
adata = ad.read_zarr(par["input"])
print(f"   {adata.n_obs} cells, {adata.n_vars} genes", flush=True)

# ---------------------------------------------------------------------------
# 2. Prepare gene names — scGPT expects a list of gene symbols
# ---------------------------------------------------------------------------
print(">> Prepare gene names", flush=True)
if "feature_name" in adata.var.columns:
    gene_names = adata.var["feature_name"].tolist()
elif "gene_name" in adata.var.columns:
    gene_names = adata.var["gene_name"].tolist()
else:
    # fall back to var index
    gene_names = adata.var_names.tolist()
print(f"   Using {len(gene_names)} gene names (first 5: {gene_names[:5]})", flush=True)

# ---------------------------------------------------------------------------
# 3. Resolve model checkpoint
# ---------------------------------------------------------------------------
print(">> Resolve scGPT model checkpoint", flush=True)
model_dir = par["model_dir"]

if not model_dir or model_dir.strip() == "":
    # Download the whole-human pre-trained model
    try:
        from scgpt.utils import load_pretrained
        model_dir = str(load_pretrained("scGPT_human"))
        print(f"   Downloaded pre-trained model to: {model_dir}", flush=True)
    except (ImportError, Exception) as e:
        # Fallback: try gdown or manual download
        print(f"   load_pretrained failed ({e}), trying manual download...", flush=True)
        import gdown
        model_dir = "/tmp/scgpt_human"
        os.makedirs(model_dir, exist_ok=True)
        # scGPT whole-human checkpoint Google Drive folder
        gdown.download_folder(
            "https://drive.google.com/drive/folders/1oWh_-ZRdhtoGQ2Fw24HP41FgLoomVo-y",
            output=model_dir,
            quiet=False,
        )
        print(f"   Downloaded to: {model_dir}", flush=True)
else:
    print(f"   Using local checkpoint: {model_dir}", flush=True)

assert os.path.isdir(model_dir), f"Model directory not found: {model_dir}"

# ---------------------------------------------------------------------------
# 4. Load scGPT model and vocabulary
# ---------------------------------------------------------------------------
print(">> Load scGPT model and vocabulary", flush=True)
from scgpt.model import TransformerModel
from scgpt.tokenizer import tokenize_and_pad_batch, random_mask_value
from scgpt.tokenizer.gene_tokenizer import GeneVocab

# Load vocabulary
vocab_file = os.path.join(model_dir, "vocab.json")
vocab = GeneVocab.from_file(vocab_file)
print(f"   Vocabulary size: {len(vocab)}", flush=True)

# Map gene names to vocab indices; keep only genes in vocab
gene_ids = np.array([vocab[g] if g in vocab else -1 for g in gene_names])
valid_mask = gene_ids >= 0
n_valid = valid_mask.sum()
print(f"   {n_valid}/{len(gene_names)} genes found in scGPT vocabulary", flush=True)

if n_valid == 0:
    raise ValueError(
        "No input genes matched the scGPT vocabulary. "
        "Check that .var['feature_name'] contains standard gene symbols."
    )

# Filter to valid genes
gene_ids_valid = gene_ids[valid_mask]

# Get the expression matrix for valid genes only
if hasattr(adata.X, "toarray"):
    expr_matrix = adata.X[:, valid_mask].toarray().astype(np.float32)
else:
    expr_matrix = np.array(adata.X[:, valid_mask], dtype=np.float32)

# ---------------------------------------------------------------------------
# 5. Load model weights
# ---------------------------------------------------------------------------
print(">> Load model weights", flush=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"   Device: {device}", flush=True)

# Read model hyperparameters from args.json if it exists
import json
args_file = os.path.join(model_dir, "args.json")
if os.path.exists(args_file):
    with open(args_file) as f:
        model_args = json.load(f)
    embsize = model_args.get("embsize", 512)
    nheads = model_args.get("nheads", 8)
    nlayers = model_args.get("nlayers", 12)
    d_hid = model_args.get("d_hid", 512)
else:
    # defaults for the whole-human model
    embsize = 512
    nheads = 8
    nlayers = 12
    d_hid = 512

ntokens = len(vocab)

model = TransformerModel(
    ntokens,
    embsize,
    nheads,
    d_hid,
    nlayers,
    vocab=vocab,
)

# Load state dict
model_file = os.path.join(model_dir, "best_model.pt")
if not os.path.exists(model_file):
    # try alternative name
    model_file = os.path.join(model_dir, "model.pt")

state_dict = torch.load(model_file, map_location=device)
model.load_state_dict(state_dict)
model.to(device)
model.eval()
print(f"   Model loaded: {embsize}-dim embeddings", flush=True)

# ---------------------------------------------------------------------------
# 6. Extract embeddings in batches
# ---------------------------------------------------------------------------
print(f">> Extract embeddings (batch_size={par['batch_size']})", flush=True)
batch_size = par["batch_size"]
max_seq_len = par["max_seq_len"]
all_embeddings = []

special_tokens = [vocab["<pad>"], vocab["<cls>"], vocab["<eoc>"]]

with torch.no_grad():
    for start in range(0, adata.n_obs, batch_size):
        end = min(start + batch_size, adata.n_obs)
        if start % (batch_size * 10) == 0:
            print(f"   Processing cells {start}–{end} / {adata.n_obs}", flush=True)

        batch_expr = expr_matrix[start:end]

        # For each cell, rank genes by expression, keep top max_seq_len
        batch_gene_ids = []
        batch_values = []
        for i in range(batch_expr.shape[0]):
            cell_expr = batch_expr[i]
            # Rank genes by expression (descending), take top max_seq_len
            nonzero = cell_expr > 0
            if nonzero.sum() == 0:
                # If no expression, use all genes with zero values
                idx = np.arange(min(len(gene_ids_valid), max_seq_len))
            else:
                ranked = np.argsort(-cell_expr)
                idx = ranked[:max_seq_len]

            batch_gene_ids.append(gene_ids_valid[idx])
            batch_values.append(cell_expr[idx])

        # Pad to same length
        max_len = max(len(g) for g in batch_gene_ids)
        padded_genes = np.full((len(batch_gene_ids), max_len), vocab["<pad>"], dtype=np.int64)
        padded_values = np.zeros((len(batch_gene_ids), max_len), dtype=np.float32)

        for i in range(len(batch_gene_ids)):
            length = len(batch_gene_ids[i])
            padded_genes[i, :length] = batch_gene_ids[i]
            padded_values[i, :length] = batch_values[i]

        gene_tensor = torch.from_numpy(padded_genes).to(device)
        value_tensor = torch.from_numpy(padded_values).to(device)

        # Forward pass — get cell embeddings from the model
        src_key_padding_mask = gene_tensor.eq(vocab["<pad>"])
        output = model._encode(
            gene_tensor,
            value_tensor,
            src_key_padding_mask=src_key_padding_mask,
        )

        # Use the CLS token embedding (first token) or mean-pool
        # scGPT convention: CLS token is prepended → take index 0
        # If model doesn't prepend CLS, mean-pool over non-padding tokens
        if output.shape[1] > max_len:
            # CLS was prepended
            cell_embs = output[:, 0, :].cpu().numpy()
        else:
            # Mean pool over non-padding positions
            mask = ~src_key_padding_mask.unsqueeze(-1).cpu()
            pooled = (output.cpu() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            cell_embs = pooled.numpy()

        all_embeddings.append(cell_embs)

embeddings = np.concatenate(all_embeddings, axis=0).astype(np.float32)
print(f"   Final embedding shape: {embeddings.shape}", flush=True)

# ---------------------------------------------------------------------------
# 7. Validate embeddings
# ---------------------------------------------------------------------------
print(">> Validate embeddings", flush=True)
assert embeddings.shape[0] == adata.n_obs, (
    f"Row mismatch: {embeddings.shape[0]} embeddings vs {adata.n_obs} cells"
)
assert embeddings.shape[1] == embsize, (
    f"Embedding dim mismatch: {embeddings.shape[1]} vs expected {embsize}"
)
assert np.isfinite(embeddings).all(), "Embeddings contain NaN or Inf values"
print(f"   PASS: {embeddings.shape[0]} cells × {embeddings.shape[1]} dims, all finite", flush=True)

# ---------------------------------------------------------------------------
# 8. Write output
# ---------------------------------------------------------------------------
print(">> Write output", flush=True)
output = ad.AnnData(
  obs=pd.DataFrame(index=adata.obs_names),
  obsm={"X_emb": embeddings},
  uns={
    "dataset_id": adata.uns["dataset_id"],
    "normalization_id": adata.uns["normalization_id"],
    "method_id": meta["name"],
  },
)
print(output, flush=True)
output.write_zarr(par["output"])
print(">> Done.", flush=True)
