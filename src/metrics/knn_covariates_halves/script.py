import sys

import numpy as np
import pandas as pd

## VIASH START
par = {
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "input_aggregated": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/aggregated.anndata.zarr",
  "output": "output.json",
  "n_neighbors": 5,
  "covariates": None,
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
covariates = par["covariates"] or list(solution.uns.get("covariates", []))
if not covariates:
  # the OpenProblems exit code for a component that does not apply to a dataset
  print("NON-APPLICABLE ERROR: the solution has no covariates", flush=True)
  sys.exit(99)
donors = ev.donors(solution)
continuous = {c: pd.api.types.is_numeric_dtype(solution.obs[c]) for c in covariates}
print("covariates:", {c: "continuous" if v else "categorical" for c, v in continuous.items()}, flush=True)

print(f">> In each held-out half, predict the covariates of each sample from its {par['n_neighbors']} nearest samples of other donors", flush=True)
per_split, per_covariate = {}, {c: [] for c in covariates}
for name, held_out, X, _ in ev.halves(solution, aggregated):
  distances = ev.euclidean_distances(X)
  scores = []
  for covariate in covariates:
    values = solution.obs[covariate].to_numpy()[held_out]
    # missing values are left out, for this covariate only
    known = ~pd.isna(values)
    if continuous[covariate]:
      y = values[known].astype(float)
      if known.sum() < 3:
        continue
      score = ev.spearman(y, ev.predict_continuous(ev.neighbours(distances[np.ix_(known, known)], par["n_neighbors"], donors[held_out][known]), y))
    else:
      y = values[known].astype(str)
      if not ev.measurable(y):
        continue
      neighbourhoods = ev.neighbours(distances[np.ix_(known, known)], par["n_neighbors"], donors[held_out][known])
      score = ev.calibrated_f1(y, ev.predict_categorical(neighbourhoods, y), clip=False)
    if score is not None:
      scores.append(score)
      per_covariate[covariate].append(score)
  per_split[name] = float(np.mean(scores)) if scores else None

print(">> Write output", flush=True)
ev.write_score(
  par["output"], aggregated, "knn_covariates_halves", per_split,
  per_covariate={c: float(np.mean(v)) if v else None for c, v in per_covariate.items()},
)
