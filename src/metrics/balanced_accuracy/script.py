import sys

import numpy as np

## VIASH START
par = {
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "input_aggregated": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/aggregated.anndata.zarr",
  "output": "output.json",
  "seed": 0,
}
meta = {
  "name": "balanced_accuracy",
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
import evaluation as ev

print(">> Read input", flush=True)
solution, aggregated = ev.read_inputs(par)
ev.require(solution, "label_probe", "fewer than 10 donors of a label in a training fold")
y = solution.obs["label"].astype(str).to_numpy()
study = ev.studies(solution)
log = ev.PreprocessingLog()

if ev.supervised(aggregated):
  # an aggregation that learns from the labels, such as AB-MIL, predicted each fold with
  # its own classifier, trained on the other folds
  print(">> Score the predictions of the held-out folds", flush=True)
  classes = ev.strings(aggregated.uns["labels"])
  position = {sample: i for i, sample in enumerate(solution.obs_names)}
  results = {}
  for name, split in sorted(aggregated.uns["cv_splits"].items()):
    repeat, fold = (int(part) for part in name.split("_")[1:])
    probabilities, fold_of = results.setdefault(repeat, (np.full((len(y), len(classes)), np.nan), np.full(len(y), -1)))
    held_out = np.array([position[str(s)] for s in split["held_out"]])
    probabilities[held_out] = np.asarray(split["probabilities"], dtype=float)
    fold_of[held_out] = fold
  results = [(repeat, *results[repeat]) for repeat in sorted(results)]
  known = np.ones(len(y), dtype=bool)
else:
  print(">> Train on the other folds and predict each fold", flush=True)
  X = np.asarray(aggregated[solution.obs_names].obsm["X_emb"], dtype=np.float64)
  classes, known, y, results = ev.out_of_fold_classifier(X, y, solution, ev.representation_spec(aggregated), log, seed=par["seed"])

per_repeat, extras = ev.classifier_cv_scores(y, known, classes, results, study)

print(">> Write output", flush=True)
ev.write_score(
  par["output"], aggregated, meta["name"], per_repeat,
  **extras, cv_grouping=str(solution.uns.get("cv_grouping")), preprocessing=log.extras(),
  supervised=ev.supervised(aggregated),
)
