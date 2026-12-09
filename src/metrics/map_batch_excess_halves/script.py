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
  "covariates": None,
}
meta = {
  "name": "map_batch_excess_halves",
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
import evaluation as ev

print(">> Read input", flush=True)
solution, aggregated = ev.read_inputs(par)
covariates = par["covariates"] or list(solution.uns.get("technical_covariates", []))
if not covariates:
  ev.not_applicable("the solution has no technical variables that can be measured")
labels = solution.obs["label"].astype(str).to_numpy()
donors = ev.donors(solution)
rng = np.random.default_rng(par["seed"])
log = ev.PreprocessingLog()

print(f">> In each held-out half, compare the technical variables shared by near samples with {par['n_permutations']} shuffles within each label", flush=True)
per_split, details = {}, {}
for name, held_out, X, _, spec in ev.halves(solution, aggregated):
  distances = ev.preprocessed_distances(X, spec, log)
  per_covariate = {}
  for covariate in covariates:
    y = solution.obs[covariate].astype(str).to_numpy()[held_out]
    _, extras = ev.map_score(
      distances, donors[held_out], y, null_strata=labels[held_out],
      k_spare=par["n_neighbors"], rng=rng, n_permutations=par["n_permutations"],
    )
    if extras["raw"] is not None and extras["null_mean"] is not None:
      per_covariate[covariate] = {"excess": extras["raw"] - extras["null_mean"], **extras}
  per_split[name] = ev.mean_or_none([c["excess"] for c in per_covariate.values()])
  details[name] = per_covariate

print(">> Write output", flush=True)
ev.write_score(
  par["output"], aggregated, meta["name"], per_split,
  per_covariate={c: ev.mean_extras({n: d[c] for n, d in details.items() if c in d}) for c in covariates},
  per_split_details=details, preprocessing=log.extras(), supervised=ev.supervised(aggregated),
)
