import json
import sys
import warnings

import anndata as ad
import numpy as np
import sklearn.linear_model
import sklearn.metrics
import sklearn.model_selection
import sklearn.pipeline
import sklearn.preprocessing

## VIASH START
par = {
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "input_aggregated": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/aggregated.anndata.zarr",
  "output": "output.json",
  "n_splits": 5,
  "n_repeats": 10,
  "seed": 0,
}
meta = {
  "name": "balanced_accuracy",
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
import evaluation as ev


def predict(X_train, y_train, X_test):
  """Predict the labels of the test samples with a classifier trained on the others."""
  train_labels = np.unique(y_train)
  # with very few samples, a fold can leave only one label to train on
  if len(train_labels) == 1:
    return np.repeat(train_labels[0], len(X_test))
  # no intercept and balanced class weights: the predictions depend only on the
  # representations, so a representation without information predicts the same
  # label for every sample, and scores 1 / number of labels
  classifier = sklearn.pipeline.make_pipeline(
    sklearn.preprocessing.StandardScaler(),
    sklearn.linear_model.LogisticRegression(
      class_weight="balanced", fit_intercept=False, max_iter=1000
    ),
  )
  classifier.fit(X_train, y_train)
  return classifier.predict(X_test)


print(">> Read input", flush=True)
solution = ad.read_zarr(par["input_solution"])
aggregated = ad.read_zarr(par["input_aggregated"])

missing = set(solution.obs_names) - set(aggregated.obs_names)
assert not missing, f"the sample representations lack samples {sorted(missing)}"

X = np.asarray(aggregated[solution.obs_names].obsm["X_emb"], dtype=np.float64)
y = solution.obs["label"].astype(str).to_numpy()
labels, counts = np.unique(y, return_counts=True)
print(f"{len(y)} samples, labels: {dict(zip(labels, counts.tolist()))}", flush=True)

if counts.max() < 2:
  raise ValueError("Every label has a single sample, so no label can be predicted from the other samples")

# the samples of a donor are always on the same side of a split, so stratified folds need
# as many donors of each label as there are folds
donors = ev.donors(solution)
donors_per_label = min(len(np.unique(donors[y == label])) for label in labels)
n_splits = int(min(par["n_splits"], max(2, donors_per_label)))
if donors_per_label < n_splits:
  print(
    f"WARNING: the least common label has {donors_per_label} donor(s), fewer than the "
    f"{n_splits} folds, so not every fold has a sample of each label",
    flush=True,
  )
  # sklearn would warn about the same for every repeat
  warnings.filterwarnings("ignore", message="The least populated class in y")
print(f">> Cross-validate with {n_splits} folds grouped by donor, repeated {par['n_repeats']} times", flush=True)

# every repeat predicts each sample once, from the folds the sample is not in
scores = []
for repeat in range(par["n_repeats"]):
  cv = sklearn.model_selection.StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=par["seed"] + repeat)
  y_pred = np.empty(len(y), dtype=object)
  for train, test in cv.split(X, y, groups=donors):
    y_pred[test] = predict(X[train], y[train], X[test])
  scores.append(sklearn.metrics.balanced_accuracy_score(y, y_pred.astype(str)))

score = float(np.mean(scores))
print(f"balanced accuracy: {score:.3f} (repeats: {min(scores):.3f} to {max(scores):.3f})", flush=True)

print(">> Write output", flush=True)
output = {
  "dataset_id": aggregated.uns["dataset_id"],
  "normalization_id": aggregated.uns["normalization_id"],
  "method_id": aggregated.uns["method_id"],
  "aggregation_id": aggregated.uns["aggregation_id"],
  "metric_ids": ["balanced_accuracy"],
  "metric_values": [score],
}
with open(par["output"], "w") as f:
  json.dump(output, f, indent=2)
