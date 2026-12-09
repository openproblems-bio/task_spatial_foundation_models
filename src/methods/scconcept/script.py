import glob
import os
import sys
import tempfile

import numpy as np
import torch
from huggingface_hub import snapshot_download

## VIASH START
par = {
    "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
    "output": "output.anndata.zarr",
    "model_name": "corpus40M-model30M",
    "model": None,
    "batch_size": 32,
    "max_tokens": None,
}
meta = {"name": "scconcept", "resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from embedder_io import organism, read_dataset, require_var, unpack_model, write_embedding  # noqa: E402
from exit_codes import exit_non_applicable  # noqa: E402

from concept import scConcept  # noqa: E402

# Pin the weights: upstream downloads from the main branch of the HF repo
HF_REPO = "theislab/scConcept"
HF_REVISION = "0dacfeaa2ac19cbd2308806ab75a2b171f92dd76"  # main as of 2026-09-08
SPECIES = {"homo_sapiens": "hsapiens", "mus_musculus": "mmusculus"}
# Species of the human-only checkpoints, so they can exit before downloading.
# The multi-species model is checked against its config after loading.
HUMAN_ONLY_MODELS = {"corpus40M-model30M", "corpus230M[human]-model170M"}

torch.manual_seed(0)
np.random.seed(0)

print(">>> Reading input", flush=True)
adata = read_dataset(par["input"])
species = SPECIES.get(organism(adata))
if species is None:
    exit_non_applicable(f"dataset_organism '{organism(adata)}' is not supported")
if par["model_name"] in HUMAN_ONLY_MODELS and species != "hsapiens":
    exit_non_applicable(f"{par['model_name']} only covers human data")
require_var(adata, "feature_id", "scConcept")
adata.var["gene_id"] = adata.var["feature_id"].astype(str).to_numpy()

print(">>> Getting model", flush=True)
if par["model"] is not None:
    # A directory laid out like the HF repo: <cache>/<model_name>/model.ckpt, ...
    cache_dir, model_temp = unpack_model(par["model"])
else:
    model_temp = tempfile.TemporaryDirectory()
    cache_dir = model_temp.name
    snapshot_download(
        repo_id=HF_REPO,
        revision=HF_REVISION,
        # escape the model name: the 170M names contain [...], a character class in patterns
        allow_patterns=[f"{glob.escape(par['model_name'])}/*", "config.yaml"],
        local_dir=cache_dir,
    )
print(f"Model files: {os.listdir(os.path.join(cache_dir, par['model_name']))}", flush=True)

# scConcept only re-downloads files that are missing, so it uses the pinned ones
concept = scConcept(repo_id=HF_REPO, cache_dir=cache_dir)
concept.load_config_and_model(model_name=par["model_name"])
if species not in concept.species:
    exit_non_applicable(f"{par['model_name']} does not cover '{species}' ({concept.species})")
if not torch.cuda.is_available():
    print("WARNING: no CUDA device found, scConcept will run on the CPU", flush=True)

print(">>> Embedding cells", flush=True)
result = concept.extract_embeddings(
    adata=adata,
    species=species,
    gene_id_column="gene_id",
    batch_size=par["batch_size"],
    max_tokens=par["max_tokens"],
    num_workers=0,
)
embedding = np.asarray(result["cls_cell_emb"], dtype=np.float32)

print(">>> Writing output", flush=True)
write_embedding(adata, embedding, meta["name"], par["output"])
