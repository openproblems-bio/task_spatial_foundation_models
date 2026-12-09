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
  "name": "probe_ordinal",
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
import evaluation as ev

KINDS = ("ordinal",)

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


def macro_mae(levels, rounded):
  """The mean absolute error within each level, averaged over the levels."""
  return float(np.mean([np.abs(rounded[levels == level] - level).mean() for level in np.unique(levels)]))


per_outcome, per_repeat = {}, {}
for outcome in outcomes:
  print(f">> {outcome}: train on the other folds and predict each fold", flush=True)
  codes = solution.obs[outcome].cat.codes.to_numpy()
  n_levels = len(solution.obs[outcome].cat.categories)
  levels = np.where(codes >= 0, codes, np.nan).astype(float)
  details = {}
  for repeat, prediction, fold_of in ev.out_of_fold_regressor(X, levels, solution, spec, log):
    scored = ~np.isnan(levels) & ~np.isnan(prediction)
    truth, score = levels[scored], prediction[scored]
    c = ev.ordinal_c_index(truth, score)
    if c is None:
      continue
    null = ev.within_fold_null(truth, score, fold_of[scored], lambda t, p: ev.rank_score(t, p, "ordinal"), rng, par["n_permutations"])
    rounded = np.clip(np.rint(score), 0, n_levels - 1)
    details[f"repeat_{repeat}"] = {
      "value": 2 * c - 1 - float(np.mean(null)),
      "null_mean": float(np.mean(null)),
      "c_index": c,
      "quadratic_weighted_kappa": float(sklearn.metrics.cohen_kappa_score(truth.astype(int), rounded.astype(int), weights="quadratic")),
      "macro_mae": macro_mae(truth, rounded),
    }
    per_repeat.setdefault(f"repeat_{repeat}", []).append(details[f"repeat_{repeat}"]["value"])
  per_outcome[outcome] = {**ev.mean_extras(details), "per_repeat": details}

print(">> Write output", flush=True)
ev.write_score(
  par["output"], aggregated, meta["name"], {r: ev.mean_or_none(v) for r, v in per_repeat.items()},
  per_outcome=per_outcome, preprocessing=log.extras(),
)
