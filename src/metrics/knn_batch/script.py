import json
import sys

import anndata as ad
import numpy as np

## VIASH START
par = {
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "input_aggregated": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/aggregated.anndata.zarr",
  "output": "output.json",
  "n_neighbors": 5,
  "covariates": None,
}
meta = {
  "name": "knn_batch",
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
from knn_prediction import calibrated_f1, euclidean_distances, predict_from_neighbours

print(">> Read input", flush=True)
solution = ad.read_zarr(par["input_solution"])
aggregated = ad.read_zarr(par["input_aggregated"])

missing = set(solution.obs_names) - set(aggregated.obs_names)
assert not missing, f"the sample representations lack samples {sorted(missing)}"

covariates = par["covariates"] or list(solution.uns.get("technical_covariates", []))
if not covariates:
  # the OpenProblems exit code for a component that does not apply to a dataset
  print("NON-APPLICABLE ERROR: the solution has no technical variables that can be measured", flush=True)
  sys.exit(99)

X = np.asarray(aggregated[solution.obs_names].obsm["X_emb"], dtype=np.float64)
distances = euclidean_distances(X)

print(f">> Predict the technical variables of each sample from its {par['n_neighbors']} nearest samples", flush=True)
mixing = []
for covariate in covariates:
  y = solution.obs[covariate].astype(str).to_numpy()
  values, counts = np.unique(y, return_counts=True)
  score = calibrated_f1(y, predict_from_neighbours(distances, y, par["n_neighbors"]))
  print(f"{covariate} {dict(zip(values, counts.tolist()))}: calibrated macro F1 {score:.3f}, mixing {1 - score:.3f}", flush=True)
  mixing.append(1 - score)
score = float(np.mean(mixing))
print(f"batch mixing: {score:.3f}", flush=True)

print(">> Write output", flush=True)
output = {
  "dataset_id": aggregated.uns["dataset_id"],
  "normalization_id": aggregated.uns["normalization_id"],
  "method_id": aggregated.uns["method_id"],
  "aggregation_id": aggregated.uns["aggregation_id"],
  "metric_ids": ["knn_batch"],
  "metric_values": [score],
}
with open(par["output"], "w") as f:
  json.dump(output, f, indent=2)
