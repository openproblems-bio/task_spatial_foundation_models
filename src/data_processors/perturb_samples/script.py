import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

## VIASH START
par = {
  "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
  "input_embedding": None,
  "output": "output.anndata.zarr",
  "output_embedding": None,
  "sizes": [50, 100, 200],
  "seed": 0,
}
meta = {
  "name": "perturb_samples",
}
## VIASH END

print(">> Read input", flush=True)
adata = ad.read_zarr(par["input"])
print(adata, flush=True)



def write_embedding(combined_obs_names, source):
  """The cell embedding of the original cells, repeated for the combined set of cells."""
  embedding = ad.read_zarr(par["input_embedding"])
  assert embedding.n_obs == adata.n_obs or "source_cell" in adata.obs, "the embedding and the dataset have different cells"
  assert source.max() < embedding.n_obs, "the embedding has fewer cells than the combined dataset refers to"
  output = ad.AnnData(
    obs=pd.DataFrame(index=combined_obs_names),
    obsm={"X_emb": np.asarray(embedding.obsm["X_emb"])[source]},
    uns=dict(embedding.uns),
  )
  print(output, flush=True)
  output.write_zarr(par["output_embedding"])


if "source_cell" in adata.obs:
  print(">> The dataset is combined already: repeat the cell embedding for it", flush=True)
  assert par["input_embedding"] and par["output_embedding"], "a combined dataset needs --input_embedding and --output_embedding"
  write_embedding(adata.obs_names, adata.obs["source_cell"].to_numpy())
  raise SystemExit(0)

rng = np.random.default_rng(par["seed"])
sample = adata.obs["sample_id"].astype(str).to_numpy()
cell_type = adata.obs["cell_type"].astype(str).to_numpy()

print(">> Split the cells of each sample into two halves, stratified by cell type, and subsample them", flush=True)
copies = {"h1": [], "h2": [], **{f"sub{n}": [] for n in par["sizes"]}}
for s in np.unique(sample):
  members = np.flatnonzero(sample == s)
  # within each cell type, every other cell of a random order, starting with a random half,
  # so that both halves get half of each cell type
  for t in np.unique(cell_type[members]):
    of_type = rng.permutation(members[cell_type[members] == t])
    first = rng.integers(2)
    copies["h1"].append(of_type[first::2])
    copies["h2"].append(of_type[1 - first::2])
  for n in par["sizes"]:
    copies[f"sub{n}"].append(np.sort(rng.choice(members, min(n, len(members)), replace=False)))

source = [np.arange(adata.n_obs)]
suffixes = [np.repeat("", adata.n_obs)]
for suffix, parts in copies.items():
  cells = np.sort(np.concatenate(parts))
  source.append(cells)
  suffixes.append(np.repeat(f"__{suffix}", len(cells)))
  print(f"{suffix}: {len(cells)} cells", flush=True)
source = np.concatenate(source)
suffixes = np.concatenate(suffixes)

print(">> Write output", flush=True)
obs = adata.obs.iloc[source].copy()
obs.index = pd.Index(adata.obs_names[source].astype(str) + suffixes)
obs["sample_id"] = pd.Categorical(sample[source] + suffixes)
obs["source_cell"] = source
output = ad.AnnData(
  obs=obs,
  var=adata.var.copy(),
  layers={name: sp.csr_matrix(layer)[source] for name, layer in adata.layers.items()},
  uns=dict(adata.uns),
)
print(output, flush=True)
output.write_zarr(par["output"])

if par["input_embedding"]:
  print(">> Repeat the cell embedding for the combined set of cells", flush=True)
  write_embedding(obs.index, source)
