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
  "name": "probe_categorical",
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
import evaluation as ev

KINDS = ("binary", "nominal")

print(">> Read input", flush=True)
solution, aggregated = ev.read_inputs(par)
types = dict(zip(solution.uns.get("outcomes", []), solution.uns.get("outcome_types", [])))
outcomes = [name for name, kind in types.items() if kind in KINDS and ev.applicable(solution, f"outcome_{name}")]
if not outcomes:
  ev.not_applicable(f"the solution has no {' or '.join(KINDS)} outcomes with enough donors")
print("outcomes:", outcomes, flush=True)
X = np.asarray(aggregated[solution.obs_names].obsm["X_emb"], dtype=np.float64)
spec = ev.representation_spec(aggregated)
log = ev.PreprocessingLog()

per_outcome, per_repeat = {}, {}
for outcome in outcomes:
  print(f">> {outcome}: train on the other folds and predict each fold", flush=True)
  values = solution.obs[outcome].to_numpy(dtype=object)
  classes, known, y, results = ev.out_of_fold_classifier(X, values, solution, spec, log, seed=par["seed"])
  if len(classes) < 2:
    print(f"{outcome}: fewer than 2 values, skipped", flush=True)
    continue
  scores, extras = ev.classifier_cv_scores(y, known, classes, results)
  per_outcome[outcome] = {"balanced_accuracy": ev.mean_or_none(scores.values()), "auroc": extras["auroc"], "per_repeat": scores}
  for repeat, value in scores.items():
    per_repeat.setdefault(repeat, []).append(value)

print(">> Write output", flush=True)
ev.write_score(
  par["output"], aggregated, meta["name"], {r: ev.mean_or_none(v) for r, v in per_repeat.items()},
  per_outcome=per_outcome, preprocessing=log.extras(),
)
