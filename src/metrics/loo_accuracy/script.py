import json

import anndata as ad
import numpy as np
import sklearn.linear_model
import sklearn.pipeline
import sklearn.preprocessing

## VIASH START
par = {
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "input_aggregated": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/aggregated.anndata.zarr",
  "output": "output.json",
}
meta = {
  "name": "loo_accuracy",
}
## VIASH END

print(">> Read input", flush=True)
solution = ad.read_zarr(par["input_solution"])
aggregated = ad.read_zarr(par["input_aggregated"])

missing = set(solution.obs_names) - set(aggregated.obs_names)
assert not missing, f"the sample representations lack samples {sorted(missing)}"

X = np.asarray(aggregated[solution.obs_names].obsm["X_emb"], dtype=np.float64)
y = solution.obs["label"].astype(str).to_numpy()
print(f"{len(y)} samples, labels: {dict(zip(*np.unique(y, return_counts=True)))}", flush=True)

print(">> Predict the label of each sample from the other samples", flush=True)
y_pred = []
for i in range(len(y)):
  train = np.arange(len(y)) != i
  train_labels = np.unique(y[train])
  if len(train_labels) == 1:
    y_pred.append(train_labels[0])
    continue
  classifier = sklearn.pipeline.make_pipeline(
    sklearn.preprocessing.StandardScaler(),
    sklearn.linear_model.LogisticRegression(max_iter=1000),
  )
  classifier.fit(X[train], y[train])
  y_pred.append(classifier.predict(X[i : i + 1])[0])

accuracy = float(np.mean(np.array(y_pred) == y))
print(f"leave-one-out accuracy: {accuracy:.3f}", flush=True)

print(">> Write output", flush=True)
output = {
  "dataset_id": aggregated.uns["dataset_id"],
  "normalization_id": aggregated.uns["normalization_id"],
  "method_id": aggregated.uns["method_id"],
  "aggregation_id": aggregated.uns["aggregation_id"],
  "metric_ids": ["loo_accuracy"],
  "metric_values": [accuracy],
}
with open(par["output"], "w") as f:
  json.dump(output, f, indent=2)
