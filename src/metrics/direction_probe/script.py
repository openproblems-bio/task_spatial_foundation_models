import sys

import numpy as np
import sklearn.metrics
import sklearn.model_selection

## VIASH START
par = {
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "input_aggregated": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/aggregated.anndata.zarr",
  "output": "output.json",
  "n_repeats": 3,
  "seed": 0,
}
meta = {
  "name": "direction_probe",
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
import evaluation as ev

print(">> Read input", flush=True)
solution, aggregated = ev.read_inputs(par)
pairs = ev.pairs(solution)
if len(pairs) == 0:
  ev.not_applicable("the solution has no pair of a reference and a target sample")
X = np.asarray(aggregated[solution.obs_names].obsm["X_emb"], dtype=np.float64)
labels = solution.obs["label"].astype(str).to_numpy()
y = labels[pairs["target"]]
print(f"{len(pairs)} pairs, labels {dict(zip(*np.unique(y, return_counts=True)))}", flush=True)

delta = X[pairs["target"]] - X[pairs["reference"]]
target = X[pairs["target"]]
spec = ev.representation_spec(aggregated)
donors = pairs["pair_id"].to_numpy()
classes = np.unique(y)
log = ev.PreprocessingLog()

print(">> Predict the label of each donor from its change, and from its target sample alone", flush=True)
per_repeat, per_repeat_target = {}, {}
n_folds = int(min(5, min((y == c).sum() for c in classes)))
for repeat in range(par["n_repeats"]):
  if n_folds < 2 or len(classes) < 2:
    break
  cv = sklearn.model_selection.StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=par["seed"] + repeat)
  predictions = {"delta": np.empty(len(y), dtype=object), "target": np.empty(len(y), dtype=object)}
  for train, test in cv.split(delta, y):
    for name, features in (("delta", delta), ("target", target)):
      model = ev.fit_classifier(features[train], y[train], donors[train], spec, log, seed=par["seed"])
      probabilities = ev.classifier_probabilities(model, features[test], y[train], classes)
      predictions[name][test] = classes[np.argmax(probabilities, axis=1)]
  per_repeat[f"repeat_{repeat}"] = float(sklearn.metrics.balanced_accuracy_score(y, predictions["delta"].astype(str)))
  per_repeat_target[f"repeat_{repeat}"] = float(sklearn.metrics.balanced_accuracy_score(y, predictions["target"].astype(str)))

print(">> Write output", flush=True)
from_target = ev.mean_or_none(per_repeat_target.values())
from_delta = ev.mean_or_none(per_repeat.values())
ev.write_score(
  par["output"], aggregated, meta["name"], per_repeat,
  balanced_accuracy_target=from_target,
  difference=None if from_target is None or from_delta is None else from_delta - from_target,
  per_repeat_target=per_repeat_target, n_pairs=len(y), preprocessing=log.extras(),
)
