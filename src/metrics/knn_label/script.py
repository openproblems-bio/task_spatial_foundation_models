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
}
meta = {
  "name": "knn_label",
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

X = np.asarray(aggregated[solution.obs_names].obsm["X_emb"], dtype=np.float64)
y = solution.obs["label"].astype(str).to_numpy()
labels, counts = np.unique(y, return_counts=True)
print(f"{len(y)} samples, labels: {dict(zip(labels, counts.tolist()))}", flush=True)

print(f">> Predict the label of each sample from its {par['n_neighbors']} nearest samples", flush=True)
y_pred = predict_from_neighbours(euclidean_distances(X), y, par["n_neighbors"])
score = calibrated_f1(y, y_pred)
print(f"calibrated macro F1: {score:.3f}", flush=True)

print(">> Write output", flush=True)
output = {
  "dataset_id": aggregated.uns["dataset_id"],
  "normalization_id": aggregated.uns["normalization_id"],
  "method_id": aggregated.uns["method_id"],
  "aggregation_id": aggregated.uns["aggregation_id"],
  "metric_ids": ["knn_label"],
  "metric_values": [score],
}
with open(par["output"], "w") as f:
  json.dump(output, f, indent=2)
