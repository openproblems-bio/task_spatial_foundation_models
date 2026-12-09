import os
import shutil
import subprocess
import sys
import tempfile

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

## VIASH START
par = {
    "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
    "output": "output.anndata.zarr",
    "model_name": "tf_sapiens",
    "model": None,
    "batch_size": 8,
    "clip_counts": 30,
}
meta = {"name": "transcriptformer", "resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from embedder_io import organism, read_dataset, require_var, unpack_model, write_embedding  # noqa: E402
from exit_codes import exit_non_applicable  # noqa: E402

# The TranscriptFormer CLI lives in its own venv because it pins anndata 0.11.4,
# which can't read every zarr store the pipeline writes. This script runs in the
# image's own Python and talks to the CLI through h5ad files.
TRANSCRIPTFORMER = os.environ.get("TRANSCRIPTFORMER_BIN") or shutil.which("transcriptformer")
assert TRANSCRIPTFORMER, "Set TRANSCRIPTFORMER_BIN to the transcriptformer executable"

# Species each checkpoint was trained on (TranscriptFormer README). Other species
# would need --pretrained-embedding files, which this component doesn't handle.
MODEL_SPECIES = {
    "tf_sapiens": {"homo_sapiens"},
    "tf_exemplar": {"homo_sapiens", "mus_musculus"},
    "tf_metazoa": {"homo_sapiens", "mus_musculus"},
}

print(">>> Reading input", flush=True)
adata = read_dataset(par["input"])
if organism(adata) not in MODEL_SPECIES[par["model_name"]]:
    exit_non_applicable(f"{par['model_name']} does not cover dataset_organism '{organism(adata)}'")
require_var(adata, "feature_id", "TranscriptFormer")
if not adata.var["feature_id"].astype(str).str.startswith("ENS").all():
    exit_non_applicable("TranscriptFormer requires Ensembl gene IDs in var['feature_id']")

work_dir = tempfile.TemporaryDirectory()

print(">>> Getting model", flush=True)
if par["model"] is not None:
    checkpoint_dir, model_temp = unpack_model(par["model"])
else:
    download_dir = os.path.join(work_dir.name, "checkpoints")
    # The CLI downloads with urllib and no timeout, so a stalled connection hangs
    # forever (seen on the GPU VM); give each attempt a time limit and retry
    for attempt in range(1, 4):
        try:
            subprocess.run(
                [TRANSCRIPTFORMER, "download", par["model_name"].replace("_", "-"),
                 "--checkpoint-dir", download_dir],
                check=True,
                timeout=30 * 60,
            )
            break
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
            print(f"Download attempt {attempt} failed: {e}", flush=True)
            shutil.rmtree(download_dir, ignore_errors=True)
            if attempt == 3:
                raise
    checkpoint_dir = os.path.join(download_dir, par["model_name"])
print(f"Checkpoint directory: '{checkpoint_dir}': {os.listdir(checkpoint_dir)}", flush=True)

print(">>> Preparing input", flush=True)
# TranscriptFormer conditions on the CELLxGENE assay label; unseen labels map to
# its 'unknown' token, but a missing column is an error.
if "assay" in adata.obs:
    assay = adata.obs["assay"].astype(object).fillna("unknown").astype(str).to_numpy()
else:
    assay = np.full(adata.n_obs, "unknown")
tf_input = ad.AnnData(
    X=sp.csr_matrix(adata.X, dtype=np.float32),
    obs=pd.DataFrame(
        {"assay": assay.astype(object), "cell_idx": np.arange(adata.n_obs)},
        index=pd.Index(adata.obs_names.astype(str), dtype=object),
    ),
    var=pd.DataFrame(index=pd.Index(adata.var["feature_id"].astype(str), dtype=object)),
)
tf_input.var["ensembl_id"] = tf_input.var_names.to_numpy(dtype=object)
input_path = os.path.join(work_dir.name, "input.h5ad")
tf_input.write_h5ad(input_path)

if torch.cuda.is_available():
    device_args = ["--device", "cuda", "--precision", "16-mixed"]
else:
    print("WARNING: no CUDA device found, TranscriptFormer will be very slow", flush=True)
    # flex_attention can't be compiled on CPU
    device_args = ["--device", "cpu", "--precision", "32", "--disable-compile-block-mask"]

print(">>> Running TranscriptFormer", flush=True)
output_dir = os.path.join(work_dir.name, "output")
subprocess.run(
    [
        TRANSCRIPTFORMER, "inference",
        "--checkpoint-path", checkpoint_dir,
        "--data-file", input_path,
        "--output-path", output_dir,
        "--output-filename", "embeddings.h5ad",
        "--batch-size", str(par["batch_size"]),
        # read cells from disk one at a time instead of densifying the whole matrix:
        # the default loader was killed at 100 GB on 189k cells (CRC atlas). Same
        # tokenisation; only the outlier and min-genes filters, both off here, differ
        "--oom-dataloader",
        "--clip-counts", str(par["clip_counts"]),
        "--gene-col-name", "ensembl_id",
        "--use-raw", "False",
        "--emb-type", "cell",
        *device_args,
    ],
    check=True,
)

result = ad.read_h5ad(os.path.join(output_dir, "embeddings.h5ad"))
cell_idx = result.obs["cell_idx"].to_numpy()
assert np.array_equal(np.sort(cell_idx), np.arange(adata.n_obs)), (
    f"TranscriptFormer returned {result.n_obs} embeddings for {adata.n_obs} cells"
)
embedding = np.asarray(result.obsm["embeddings"])[np.argsort(cell_idx)]

print(">>> Writing output", flush=True)
write_embedding(adata, embedding, meta["name"], par["output"])
work_dir.cleanup()
