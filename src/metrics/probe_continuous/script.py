import sys

import numpy as np
import sklearn.metrics

## VIASH START
par = {
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "input_aggregated": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/aggregated.anndata.zarr",
  "output": "output.json",
  "n_permutations": 200,
  "seed": 0,
}
meta = {
  "name": "probe_continuous",
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
import evaluation as ev

KINDS = ("continuous",)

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
rng = np.random.default_rng(par["seed"])

per_outcome, per_repeat = {}, {}
for outcome in outcomes:
  print(f">> {outcome}: train on the other folds and predict each fold", flush=True)
  values = solution.obs[outcome].to_numpy(dtype=float)
  details = {}
  for repeat, prediction, fold_of in ev.out_of_fold_regressor(X, values, solution, spec, log):
    scored = ~np.isnan(values) & ~np.isnan(prediction)
    rho = ev.rank_score(values[scored], prediction[scored], "continuous")
    if rho is None:
      continue
    null = ev.within_fold_null(values[scored], prediction[scored], fold_of[scored], lambda t, p: ev.rank_score(t, p, "continuous"), rng, par["n_permutations"])
    details[f"repeat_{repeat}"] = {
      "value": rho - float(np.mean(null)),
      "spearman": rho,
      "null_mean": float(np.mean(null)),
      "r2": float(sklearn.metrics.r2_score(values[scored], prediction[scored])),
    }
    per_repeat.setdefault(f"repeat_{repeat}", []).append(details[f"repeat_{repeat}"]["value"])
  per_outcome[outcome] = {**ev.mean_extras(details), "per_repeat": details}

print(">> Write output", flush=True)
ev.write_score(
  par["output"], aggregated, meta["name"], {r: ev.mean_or_none(v) for r, v in per_repeat.items()},
  per_outcome=per_outcome, preprocessing=log.extras(),
)
