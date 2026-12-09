import sys

import numpy as np

## VIASH START
par = {
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "input_aggregated": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/aggregated.anndata.zarr",
  "output": "output.json",
  "n_neighbors": 5,
  "covariates": None,
}
meta = {
  "name": "knn_batch_halves",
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
donors = ev.donors(solution)

print(f">> In each held-out half, predict the technical variables of each sample from its {par['n_neighbors']} nearest samples of other donors", flush=True)
per_split, per_covariate = {}, {c: [] for c in covariates}
for name, held_out, X, _ in ev.halves(solution, aggregated):
  neighbourhoods = ev.neighbours(ev.euclidean_distances(X), par["n_neighbors"], donors[held_out])
  mixing = []
  for covariate in covariates:
    y = solution.obs[covariate].astype(str).to_numpy()[held_out]
    # a variable that cannot be measured in this half is left out of it
    if not ev.measurable(y):
      continue
    score = ev.calibrated_f1(y, ev.predict_categorical(neighbourhoods, y))
    if score is not None:
      mixing.append(1 - score)
      per_covariate[covariate].append(1 - score)
  per_split[name] = float(np.mean(mixing)) if mixing else None

print(">> Write output", flush=True)
ev.write_score(
  par["output"], aggregated, "knn_batch_halves", per_split,
  per_covariate={c: float(np.mean(v)) if v else None for c, v in per_covariate.items()},
)
