import sys
from warnings import warn

import anndata as ad
import scimilarity
import torch

## VIASH START
par = {
    "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
    "output": "output.anndata.zarr",
    "model": "model_v1.1",
}
meta = {"name": "scimilarity", "resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from embedder_io import read_dataset, require_human, require_var, unpack_model, write_embedding  # noqa: E402

print(">>> Reading input", flush=True)
adata = read_dataset(par["input"])
require_human(adata, "SCimilarity")
require_var(adata, "feature_name", "SCimilarity")

print(">>> Loading model", flush=True)
model_dir, model_temp = unpack_model(par["model"])
use_gpu = torch.cuda.is_available()
embedder = scimilarity.cell_embedding.CellEmbedding(model_path=model_dir, use_gpu=use_gpu)
print(f"SCimilarity {scimilarity.__version__}, use_gpu={use_gpu}", flush=True)

print(">>> Aligning genes", flush=True)
x = ad.AnnData(X=adata.X.copy(), layers={"counts": adata.X.copy()})
x.obs_names = adata.obs_names
x.var_names = adata.var["feature_name"].astype(str).to_numpy()

# Lower the overlap threshold for small (e.g. subsampled test) datasets
gene_overlap_threshold = 5000
if 0.8 * x.n_vars < gene_overlap_threshold:
    gene_overlap_threshold = int(0.8 * x.n_vars)
    warn(f"Only {x.n_vars} genes, lowering gene_overlap_threshold to {gene_overlap_threshold}")
# align_dataset reindexes by symbol, so duplicate symbols must be merged first
x = scimilarity.utils.consolidate_duplicate_symbols(x)
x = scimilarity.utils.align_dataset(
    x, embedder.gene_order, gene_overlap_threshold=gene_overlap_threshold
)
x = scimilarity.utils.lognorm_counts(x)
assert list(x.obs_names) == list(adata.obs_names), "SCimilarity reordered the cells"

print(">>> Embedding cells", flush=True)
embedding = embedder.get_embeddings(x.X)

print(">>> Writing output", flush=True)
write_embedding(adata, embedding, meta["name"], par["output"])
