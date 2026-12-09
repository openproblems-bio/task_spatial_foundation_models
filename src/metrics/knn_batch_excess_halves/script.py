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
  "name": "knn_batch_excess_halves",
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
import evaluation as ev

print(">> Read input", flush=True)
solution, aggregated = ev.read_inputs(par)
covariates = par["covariates"] or list(solution.uns.get("technical_covariates", []))
if not covariates:
  # the OpenProblems exit code for a component that does not apply to a dataset
  print("NON-APPLICABLE ERROR: the solution has no technical variables that can be measured", flush=True)
  sys.exit(99)
labels_all = solution.obs["label"].astype(str).to_numpy()
donors = ev.donors(solution)
rng = np.random.default_rng(par["seed"])

print(f">> In each held-out half, compare how well the technical variables are predicted with {par['n_permutations']} shuffles within each label", flush=True)
per_split, details = {}, {}
for name, held_out, X, _ in ev.halves(solution, aggregated):
  neighbourhoods = ev.neighbours(ev.euclidean_distances(X), par["n_neighbors"], donors[held_out])
  details[name] = {}
  for covariate in covariates:
    y = solution.obs[covariate].astype(str).to_numpy()[held_out]
    # a variable that cannot be measured in this half is left out of it
    if not ev.measurable(y):
      continue
    observed = ev.calibrated_f1(y, ev.predict_categorical(neighbourhoods, y), clip=False)
    if observed is None:
      continue
    null = ev.within_label_null(neighbourhoods, y, labels_all[held_out], par["n_permutations"], rng)
    details[name][covariate] = {
      "excess": observed - float(null.mean()),
      "observed": observed,
      "null_mean": float(null.mean()),
      "p_value": float((1 + (null >= observed).sum()) / (1 + len(null))),
    }
  excesses = [d["excess"] for d in details[name].values()]
  per_split[name] = float(np.mean(excesses)) if excesses else None

print(">> Write output", flush=True)
ev.write_score(par["output"], aggregated, "knn_batch_excess_halves", per_split, per_split_details=details)
