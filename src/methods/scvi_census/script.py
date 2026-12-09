import os
import sys
import tempfile
import urllib.request

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scvi

## VIASH START
par = {
    "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
    "output": "output.anndata.zarr",
    "census_version": "2025-11-08",
    "model": None,
}
meta = {"name": "scvi_census", "resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from embedder_io import organism, read_dataset, require_var, unpack_model, write_embedding  # noqa: E402
from exit_codes import exit_non_applicable  # noqa: E402

MODEL_URL = "https://cellxgene-contrib-public.s3.us-west-2.amazonaws.com/models/scvi/{version}/{organism}/model.pt"

print(">>> Reading input", flush=True)
adata = read_dataset(par["input"])
if organism(adata) not in ("homo_sapiens", "mus_musculus"):
    exit_non_applicable(f"No Census scVI model for dataset_organism '{organism(adata)}'")
require_var(adata, "feature_id", "scVI-Census")

print(">>> Getting model", flush=True)
if par["model"] is not None:
    model_dir, model_temp = unpack_model(par["model"])
else:
    model_temp = tempfile.TemporaryDirectory()
    model_dir = model_temp.name
    url = MODEL_URL.format(version=par["census_version"], organism=organism(adata))
    print(f"Downloading {url}", flush=True)
    urllib.request.urlretrieve(url, os.path.join(model_dir, "model.pt"))

print(">>> Aligning genes to the model", flush=True)
# The model's genes are Ensembl IDs without version suffix. Pad missing genes
# with zeros sparsely here: prepare_query_anndata would build a dense
# cells x missing-genes matrix, which doesn't fit for large datasets.
reference_genes = scvi.model.SCVI.prepare_query_anndata(
    ad.AnnData(var=pd.DataFrame(index=["placeholder"])), model_dir, return_reference_var_names=True
)
reference_index = {gene: i for i, gene in enumerate(reference_genes)}
gene_ids = adata.var["feature_id"].astype(str).str.replace(r"\.\d+$", "", regex=True).to_numpy()
src, dst, seen = [], [], set()
for j, gene in enumerate(gene_ids):
    if gene in reference_index and gene not in seen:
        src.append(j)
        dst.append(reference_index[gene])
        seen.add(gene)
overlap = len(dst) / len(reference_genes)
print(f"{len(dst)} of {len(reference_genes)} model genes found in the dataset ({overlap:.0%})", flush=True)
if overlap < 0.8:
    print("WARNING: scvi-tools recommends at least 80% of the model's genes", flush=True)
mapping = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(adata.n_vars, len(reference_genes)))

# The encoder does not see the batch (the model was trained with
# encode_covariates=False), so any constant label works; Census uses a dummy one
query = ad.AnnData(
    X=(sp.csr_matrix(adata.X, dtype=np.float32) @ mapping).tocsr(),
    obs=pd.DataFrame({"batch": "unassigned"}, index=pd.RangeIndex(adata.n_obs).astype(str)),
    var=pd.DataFrame(index=reference_genes),
)

print(">>> Embedding cells", flush=True)
# CZI's procedure for embedding new data with the Census model: no training
vae_q = scvi.model.SCVI.load_query_data(query, model_dir)
vae_q.is_trained = True
embedding = vae_q.get_latent_representation()

print(">>> Writing output", flush=True)
write_embedding(adata, embedding, meta["name"], par["output"])
