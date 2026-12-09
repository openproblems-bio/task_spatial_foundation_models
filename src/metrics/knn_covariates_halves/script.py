import sys

import numpy as np

## VIASH START
par = {
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "input_aggregated": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/aggregated.anndata.zarr",
  "output": "output.json",
  "n_neighbors": 5,
  "n_permutations": 200,
  "seed": 0,
}
meta = {
  "name": "knn_covariates_halves",
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
import evaluation as ev

print(">> Read input", flush=True)
solution, aggregated = ev.read_inputs(par)
types = dict(zip(solution.uns.get("outcomes", []), solution.uns.get("outcome_types", [])))
outcomes = {
  name: kind for name, kind in types.items()
  if kind != "survival" and ev.applicable(solution, f"outcome_{name}")
}
if not outcomes:
  ev.not_applicable("the solution has no outcomes other than the label and survival with enough donors")
print("outcomes:", outcomes, flush=True)
labels = solution.obs["label"].astype(str).to_numpy()
donors = ev.donors(solution)
rng = np.random.default_rng(par["seed"])
log = ev.PreprocessingLog()


def values_of(name):
  """The values of an outcome: as they are for a categorical one, as numbers (ordinal levels
  as integer codes) otherwise, with NaN where missing."""
  column = solution.obs[name]
  if outcomes[name] in ("binary", "nominal"):
    return column.to_numpy()
  if outcomes[name] == "ordinal":
    return np.where(column.cat.codes.to_numpy() >= 0, column.cat.codes.to_numpy(), np.nan)
  return column.to_numpy(dtype=float)


print(">> In each held-out half, compare each sample with the nearest samples of other donors with the same label", flush=True)
per_split, details = {}, {}
for name, held_out, X, _, spec in ev.halves(solution, aggregated):
  distances = ev.preprocessed_distances(X, spec, log)
  strata = labels[held_out]
  per_outcome = {}
  for outcome, kind in outcomes.items():
    values = values_of(outcome)[held_out]
    if kind in ("binary", "nominal"):
      score, extras = ev.map_score(
        distances, donors[held_out], values, strata=strata, null_strata=strata,
        k_spare=par["n_neighbors"], rng=rng, n_permutations=par["n_permutations"],
      )
    else:
      score, extras = ev.neighbour_mean_score(
        distances, donors[held_out], values, kind, strata=strata, null_strata=strata,
        k=par["n_neighbors"], rng=rng, n_permutations=par["n_permutations"],
      )
    if score is not None:
      per_outcome[outcome] = {"score": score, **extras}
  per_split[name] = ev.mean_or_none([o["score"] for o in per_outcome.values()])
  details[name] = per_outcome

print(">> Write output", flush=True)
ev.write_score(
  par["output"], aggregated, meta["name"], per_split,
  per_outcome={o: ev.mean_extras({n: d[o] for n, d in details.items() if o in d}) for o in outcomes},
  per_split_details=details, preprocessing=log.extras(), supervised=ev.supervised(aggregated),
)
