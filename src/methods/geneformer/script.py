import os
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from geneformer import EmbExtractor, TranscriptomeTokenizer
from huggingface_hub import hf_hub_download

## VIASH START
par = {
    "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
    "output": "output.anndata.zarr",
    "model": "Geneformer-V2-104M",
    "emb_mode": "cell",
    "forward_batch_size": 100,
}
meta = {"name": "geneformer", "resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from embedder_io import read_dataset, require_human, require_var, write_embedding  # noqa: E402
from exit_codes import exit_non_applicable  # noqa: E402

# Upstream reorganised the repo for Geneformer V2 on 2025-06-18: the gf-*-i4096 model
# directories were dropped from main and the gc95M dictionaries were renamed to gc104M
# (the files are byte-identical). Pin each model to a revision that has it, so a future
# reshuffle on main can't break the method again.
REVISION_V1_LAYOUT = "42dbf0ae41244b93f1c3735fa393a966ffe64dfa"  # 2025-06-13
REVISION_V2_LAYOUT = "1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5"  # 2026-09-12

DICTIONARIES_30M = {"subfolder": "geneformer/gene_dictionaries_30m", "suffix": "gc30M"}
DICTIONARIES_95M = {"subfolder": "geneformer", "suffix": "gc95M"}
DICTIONARIES_104M = {"subfolder": "geneformer", "suffix": "gc104M"}

# special_token: whether the model was trained with CLS and EOS tokens
MODELS = {
    "Geneformer-V2-104M": {
        "revision": REVISION_V2_LAYOUT,
        "input_size": 4096,
        "special_token": True,
        "dictionaries": DICTIONARIES_104M,
    },
    "Geneformer-V2-316M": {
        "revision": REVISION_V2_LAYOUT,
        "input_size": 4096,
        "special_token": True,
        "dictionaries": DICTIONARIES_104M,
    },
    "gf-6L-30M-i2048": {
        "revision": REVISION_V1_LAYOUT,
        "input_size": 2048,
        "special_token": False,
        "dictionaries": DICTIONARIES_30M,
    },
    "gf-12L-30M-i2048": {
        "revision": REVISION_V1_LAYOUT,
        "input_size": 2048,
        "special_token": False,
        "dictionaries": DICTIONARIES_30M,
    },
    "gf-12L-95M-i4096": {
        "revision": REVISION_V1_LAYOUT,
        "input_size": 4096,
        "special_token": True,
        "dictionaries": DICTIONARIES_95M,
    },
    "gf-20L-95M-i4096": {
        "revision": REVISION_V1_LAYOUT,
        "input_size": 4096,
        "special_token": True,
        "dictionaries": DICTIONARIES_95M,
    },
}

n_processors = os.cpu_count()

print(">>> Reading input...", flush=True)
adata = read_dataset(par["input"])
require_human(adata, "Geneformer")
require_var(adata, "feature_id", "Geneformer")

# plain values: a named index clashes with the feature_id column when writing
adata.var_names = adata.var["feature_id"].astype(str).to_numpy()
if not all(name.startswith("ENSG") for name in adata.var_names):
    exit_non_applicable("Geneformer requires Ensembl gene IDs in var['feature_id']")

if not torch.cuda.is_available():
    print("WARNING: no CUDA device found, Geneformer will be very slow", flush=True)

print(f">>> Getting settings for model '{par['model']}'...", flush=True)
model_details = MODELS[par["model"]]
print(model_details, flush=True)

if par["emb_mode"] == "cls" and not model_details["special_token"]:
    raise ValueError(
        f"emb_mode 'cls' needs a model with a CLS token, which '{par['model']}' does not have"
    )

print(">>> Getting model dictionary files...", flush=True)
dictionaries = model_details["dictionaries"]
dictionary_files = {
    key: hf_hub_download(
        repo_id="ctheodoris/Geneformer",
        subfolder=dictionaries["subfolder"],
        filename=f"{prefix}_{dictionaries['suffix']}.pkl",
        revision=model_details["revision"],
    )
    for key, prefix in {
        "ensembl_mapping": "ensembl_mapping_dict",
        "gene_median": "gene_median_dictionary",
        "gene_name_id": "gene_name_id_dict",
        "token": "token_dictionary",
    }.items()
}

print(">>> Creating working directory...", flush=True)
work_dir = TemporaryDirectory()
input_dir = os.path.join(work_dir.name, "input")
os.makedirs(input_dir)
tokenized_dir = os.path.join(work_dir.name, "tokenized")
os.makedirs(tokenized_dir)
embedding_dir = os.path.join(work_dir.name, "embedding")
os.makedirs(embedding_dir)
print(f"Working directory: '{work_dir.name}'", flush=True)

print(">>> Preparing data...", flush=True)
adata.var["ensembl_id"] = adata.var_names
adata.obs["n_counts"] = np.ravel(adata.X.sum(axis=1))
# Geneformer sorts cells by length before embedding them, so carry each cell's position
# through tokenization and embedding to restore the input order afterwards
adata.obs["cell_idx"] = np.arange(adata.n_obs)
adata.write_h5ad(os.path.join(input_dir, "input.h5ad"))
print(adata)


# Function to try parallel execution and fall batch to a single processor if it fails
def tryParallelFunction(fun, label):
    try:
        fun(nproc=n_processors)
    except RuntimeError as e:
        # Retry with nproc=1 if error message contains "One of the subprocesses has abruptly died"
        if "subprocess" in str(e) and "died" in str(e):
            print(f"{label} failed. Error message: {e}", flush=True)
            print("Retrying with nproc=1", flush=True)
            fun(nproc=1)
        else:
            raise e


print(">>> Tokenizing data...", flush=True)
print(
    f"Input size: {model_details['input_size']}, "
    f"Special token: {model_details['special_token']}"
)


def tokenize_data(nproc):
    tokenizer = TranscriptomeTokenizer(
        custom_attr_name_dict={"cell_idx": "cell_idx"},
        nproc=nproc,
        model_input_size=model_details["input_size"],
        special_token=model_details["special_token"],
        gene_median_file=dictionary_files["gene_median"],
        token_dictionary_file=dictionary_files["token"],
        gene_mapping_file=dictionary_files["ensembl_mapping"],
    )

    tokenizer.tokenize_data(input_dir, tokenized_dir, "tokenized", file_format="h5ad")

    return tokenizer


tokenizer = tryParallelFunction(tokenize_data, "Tokenizing data")

print(f">>> Getting model files for model '{par['model']}'...", flush=True)
model_files = {
    "model": hf_hub_download(
        repo_id="ctheodoris/Geneformer",
        subfolder=par["model"],
        filename="model.safetensors",
        revision=model_details["revision"],
    ),
    "config": hf_hub_download(
        repo_id="ctheodoris/Geneformer",
        subfolder=par["model"],
        filename="config.json",
        revision=model_details["revision"],
    ),
}
model_dir = os.path.dirname(model_files["model"])

print(">>> Extracting embeddings...", flush=True)
embedder = EmbExtractor(
    emb_mode=par["emb_mode"],
    max_ncells=None,
    emb_label=["cell_idx"],
    forward_batch_size=par["forward_batch_size"],
    token_dictionary_file=dictionary_files["token"],
)
embedder.extract_embs(
    model_dir,
    os.path.join(tokenized_dir, "tokenized.dataset"),
    embedding_dir,
    "embedding",
)
embedding_df = pd.read_csv(os.path.join(embedding_dir, "embedding.csv"), index_col=0)
embedding_df = embedding_df.sort_values("cell_idx")
assert np.array_equal(embedding_df["cell_idx"].to_numpy(), np.arange(adata.n_obs)), (
    "Geneformer did not return exactly one embedding per input cell"
)
embedding = embedding_df.drop(columns="cell_idx").to_numpy()

print(">>> Writing output...", flush=True)
write_embedding(adata, embedding, meta["name"], par["output"])
work_dir.cleanup()
print(">>> Done!", flush=True)
