import os
import sys
import tempfile

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch
from huggingface_hub import hf_hub_download

## VIASH START
par = {
    "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
    "output": "output.anndata.zarr",
    "model": None,
    "embedding": "all",
    "max_len": 2000,
    "batch_size": 64,
    "chunk_size": 20000,
}
meta = {"name": "scprint2", "resources_dir": "src/utils"}
## VIASH END

sys.path.append(os.path.abspath(meta["resources_dir"]))
from embedder_io import organism, read_dataset, require_var, write_embedding  # noqa: E402
from exit_codes import exit_non_applicable  # noqa: E402

from scdataloader import Preprocessor  # noqa: E402
from scdataloader.utils import load_genes  # noqa: E402
from scprint2 import scPRINT2  # noqa: E402
from scprint2.tasks import Embedder  # noqa: E402

# scanpy 1.11 (pinned by scPRINT-2's dependencies) calls .getnnz() on the neighbour
# matrix, which scipy >= 1.16 sparse arrays no longer have. It only uses that code path
# above a few thousand cells (approximate neighbours), so the 1,600-cell test passed but
# 20,000-cell chunks failed. Give csr_array its getnnz back.
if not hasattr(sp.csr_array, "getnnz"):
    def _getnnz(self, axis=None):
        if axis is None:
            return self.nnz
        csr = self.tocsr()
        if axis == 1:
            return np.diff(csr.indptr)
        return np.bincount(csr.indices, minlength=csr.shape[1])

    sp.csr_array.getnnz = _getnnz

HF_REPO = "jkobject/scPRINT"
HF_REVISION = "8e1ad1a1bc40c1fc2f4f1700fe27923eea9a2bed"
CHECKPOINT = "small-v2.ckpt"  # the documented scPRINT-2 checkpoint
ORGANISMS = {"homo_sapiens": "NCBITaxon:9606", "mus_musculus": "NCBITaxon:10090"}

# genes are sampled per cell and attention dropout stays on at inference
torch.manual_seed(0)
np.random.seed(0)

output_path = os.path.abspath(par["output"])

print(">>> Reading input", flush=True)
adata = read_dataset(par["input"])
if organism(adata) not in ORGANISMS:
    exit_non_applicable(f"scPRINT-2 is set up here for human and mouse, not '{organism(adata)}'")
require_var(adata, "feature_id", "scPRINT-2")

print(">>> Loading model", flush=True)
checkpoint = par["model"] or hf_hub_download(HF_REPO, CHECKPOINT, revision=HF_REVISION)
model = scPRINT2.load_from_checkpoint(checkpoint, precpt_gene_emb=None, gene_pos_file=None)
# Genes the model knows but the ontology doesn't must be removed, otherwise the
# gene indices shift silently (scPRINT-2 issue #3); this is what its CLI does
missing = set(model.genes) - set(load_genes(model.organisms).index)
if missing:
    print(f"Removing {len(missing)} model genes missing from the gene ontology", flush=True)
    model._rm_genes(missing)
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cpu":
    print("WARNING: no CUDA device found, scPRINT-2 will be slow", flush=True)
    model = model.to(torch.float32)
model = model.to(device)

# Preprocessing and embedding as in the scPRINT-2 CLI (scprint2 1.0.3, cli.py),
# but without dropping cells, so every input cell gets an embedding
preprocessor = Preprocessor(
    do_postp=model.expr_emb_style == "metacell",
    force_preprocess=True,
    skip_validate=True,
    use_raw=False,
    is_symbol=False,
    filter_cell_by_counts=False,
    min_nnz_genes=0,
    min_dataset_size=0,
    # the default (10,000 mapped genes) rejects small gene panels
    min_valid_genes_id=min(int(0.9 * adata.n_vars), 10_000),
    organisms=model.organisms,
)
embedder = Embedder(
    how="most expr",  # recommended by the authors over the default random sampling
    max_len=par["max_len"],
    batch_size=par["batch_size"],
    pred_embedding=["all"],
    doclass=False,
    doplot=False,
    use_knn=model.expr_emb_style == "metacell",
    num_workers=0,
)

# The Embedder writes temporary files to ./data
work_dir = tempfile.TemporaryDirectory()
os.chdir(work_dir.name)

counts = sp.csr_matrix(adata.X, dtype=np.float32)
var = pd.DataFrame(index=adata.var["feature_id"].astype(str).str.replace(r"\.\d+$", "", regex=True).to_numpy())
embedding = None
# Each chunk is embedded on its own; the kNN of the metacell input is then
# computed within the chunk
for start in range(0, adata.n_obs, par["chunk_size"]):
    stop = min(start + par["chunk_size"], adata.n_obs)
    print(f">>> Embedding cells {start}-{stop} of {adata.n_obs}", flush=True)
    chunk = ad.AnnData(
        X=counts[start:stop],
        obs=pd.DataFrame(
            {"organism_ontology_term_id": ORGANISMS[organism(adata)], "cell_idx": np.arange(start, stop)},
            index=adata.obs_names[start:stop],
        ),
        var=var,
    )
    chunk.var_names_make_unique()
    chunk = preprocessor(chunk)
    # the Preprocessor replaces obs_names, but keeps the rows in order
    assert np.array_equal(chunk.obs["cell_idx"].to_numpy(), np.arange(start, stop)), (
        "scPRINT-2 preprocessing dropped or reordered cells"
    )
    if model.expr_emb_style == "metacell":
        sc.pp.neighbors(chunk, use_rep="X_pca")
        # the large-data path returns csr_array; give scPRINT-2 the csr_matrix it
        # gets on small data, whose row indexing it was written for
        for key in ("distances", "connectivities"):
            chunk.obsp[key] = sp.csr_matrix(chunk.obsp[key])
    chunk, _ = embedder(model, chunk)
    if par["embedding"] == "all":
        chunk_emb = chunk.obsm["scprint_emb"]
    else:
        keys = [k for k in chunk.obsm if k.startswith("scprint_emb_")]
        if par["embedding"] == "other":
            keys = ["scprint_emb_other"]
        else:  # no_assay
            keys = [k for k in keys if "assay" not in k]
        chunk_emb = np.hstack([chunk.obsm[k] for k in keys])
    if embedding is None:
        embedding = np.zeros((adata.n_obs, chunk_emb.shape[1]), dtype=np.float32)
    embedding[start:stop] = chunk_emb

print(">>> Writing output", flush=True)
write_embedding(adata, embedding, meta["name"], output_path)
