import hashlib
import os
import pickle
import sys
import tempfile
import urllib.request
import zipfile

import numpy as np
import scipy.sparse as sp

## VIASH START
par = {
    "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
    "output": "output.anndata.zarr",
    "embedding_model": "ada_002",
    "embeddings": None,
}
meta = {"name": "genept", "resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from embedder_io import read_dataset, require_human, require_var, write_embedding  # noqa: E402

# GenePT gene embeddings, Zenodo record 10833191 (version 2, CC-BY-4.0): OpenAI text
# embeddings of each gene's NCBI summary
ZENODO_URL = "https://zenodo.org/records/10833191/files/GenePT_emebdding_v2.zip?download=1"
ZENODO_MD5 = "3f6ce4317e3a0091978ae5cb8fbf05a3"
ZIP_MEMBERS = {
    "ada_002": "GenePT_gene_embedding_ada_text.pickle",  # 1536 dimensions
    "text_embedding_3_large": "GenePT_gene_protein_embedding_model_3_text.pickle.",  # 3072
}


class PlainDataUnpickler(pickle.Unpickler):
    """The embeddings are a dict of lists of floats, so refuse to load any object type."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Refusing to load {module}.{name}")


def md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


print(">>> Reading input", flush=True)
adata = read_dataset(par["input"])
require_human(adata, "GenePT")
require_var(adata, "feature_name", "GenePT")

print(">>> Loading gene embeddings", flush=True)
temp = tempfile.TemporaryDirectory()
path = par["embeddings"]
if path is None:
    path = os.path.join(temp.name, "genept.zip")
    print(f"Downloading {ZENODO_URL}", flush=True)
    urllib.request.urlretrieve(ZENODO_URL, path)
    assert md5(path) == ZENODO_MD5, "GenePT download does not match the Zenodo checksum"
if zipfile.is_zipfile(path):
    with zipfile.ZipFile(path) as archive:
        # the files sit in a GenePT_emebdding_v2/ folder in the archive
        wanted = ZIP_MEMBERS[par["embedding_model"]]
        member = next(name for name in archive.namelist() if os.path.basename(name) == wanted)
        with archive.open(member) as f:
            gene_embeddings = PlainDataUnpickler(f).load()
else:  # an extracted pickle
    with open(path, "rb") as f:
        gene_embeddings = PlainDataUnpickler(f).load()
temp.cleanup()
print(f"{len(gene_embeddings)} gene embeddings", flush=True)

print(">>> Matching genes", flush=True)
# exact symbol first, then case-insensitive
upper = {}
for gene in gene_embeddings:
    upper.setdefault(gene.upper(), gene)
symbols = adata.var["feature_name"].astype(str).to_numpy()
matched_cols, keys = [], []
for j, gene in enumerate(symbols):
    key = gene if gene in gene_embeddings else upper.get(gene.upper())
    if key is not None:
        matched_cols.append(j)
        keys.append(key)
print(f"{len(matched_cols)} of {len(symbols)} genes have an embedding", flush=True)
gene_matrix = np.asarray([gene_embeddings[key] for key in keys], dtype=np.float32)
del gene_embeddings

print(">>> Computing GenePT-w cell embeddings", flush=True)
# GenePT-w (Chen & Zou, Methods): normalise each cell to 10,000 counts over all
# genes, log1p, average the gene embeddings weighted by expression, and scale
# each cell embedding to unit L2 norm (which makes sum vs. average irrelevant)
counts = sp.csr_matrix(adata.X, dtype=np.float32)
totals = np.asarray(counts.sum(axis=1)).ravel()
scale = np.divide(1e4, totals, out=np.zeros_like(totals), where=totals > 0)
expr = sp.diags(scale) @ counts
expr.data = np.log1p(expr.data)
embedding = np.asarray(expr[:, matched_cols] @ gene_matrix)
norms = np.linalg.norm(embedding, axis=1, keepdims=True)
n_empty = int((norms == 0).sum())
if n_empty:
    print(f"WARNING: {n_empty} cells express none of the matched genes; their embedding is zero", flush=True)
embedding = np.divide(embedding, norms, out=np.zeros_like(embedding), where=norms > 0)

print(">>> Writing output", flush=True)
write_embedding(adata, embedding, meta["name"], par["output"])
