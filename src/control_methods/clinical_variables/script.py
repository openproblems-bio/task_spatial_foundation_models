import anndata as ad
import numpy as np
import pandas as pd

## VIASH START
par = {
  "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "output": "output.anndata.zarr",
}
meta = {
  "name": "clinical_variables",
}
## VIASH END

print(">> Read input", flush=True)
adata = ad.read_zarr(par["input"])
solution = ad.read_zarr(par["input_solution"])

types = dict(zip(solution.uns.get("outcomes", []), solution.uns.get("outcome_types", [])))
outcomes = {name: kind for name, kind in types.items() if kind != "survival"}
sample_of_cell = adata.obs["sample_id"].astype(str).to_numpy()
missing = set(sample_of_cell) - set(solution.obs_names)
assert not missing, f"some cells belong to samples that are not in the solution: {sorted(missing)[:5]}"
row_of_cell = solution.obs_names.get_indexer(sample_of_cell)

print(f">> Encode the clinical variables of the sample of each cell: {outcomes}", flush=True)
blocks = []
for name, kind in outcomes.items():
  column = solution.obs[name]
  if kind in ("binary", "nominal"):
    values = column.astype(object).where(column.notna(), None).to_numpy()
    levels = sorted({str(v) for v in values if v is not None})
    one_hot = np.array([[str(v) == level if v is not None else False for level in levels] for v in values], dtype=np.float64)
    blocks.append(one_hot.reshape(len(values), len(levels)))
  else:
    numbers = column.cat.codes.where(column.cat.codes >= 0).to_numpy(dtype=float) if kind == "ordinal" else column.to_numpy(dtype=float)
    std = np.nanstd(numbers)
    standardized = (numbers - np.nanmean(numbers)) / (std if std > 0 else 1)
    blocks.append(np.nan_to_num(standardized)[:, None])
# without other clinical variables, every cell gets the same vector
per_sample = np.concatenate(blocks, axis=1) if blocks else np.zeros((solution.n_obs, 1))
embedding = per_sample[row_of_cell]
print(f"{embedding.shape[1]} dimensions", flush=True)

print(">> Write output", flush=True)
output = ad.AnnData(
  obs=pd.DataFrame(index=adata.obs_names),
  obsm={"X_emb": embedding},
  uns={
    "dataset_id": adata.uns["dataset_id"],
    "normalization_id": adata.uns["normalization_id"],
    "method_id": meta["name"],
  },
)
print(output, flush=True)
output.write_zarr(par["output"])
