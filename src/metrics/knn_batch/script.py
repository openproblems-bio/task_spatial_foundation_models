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
  "name": "knn_batch",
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
X = np.asarray(aggregated[solution.obs_names].obsm["X_emb"], dtype=np.float64)

print(f">> Predict the technical variables of each sample from its {par['n_neighbors']} nearest samples of other donors", flush=True)
neighbourhoods = ev.neighbours(ev.euclidean_distances(X), par["n_neighbors"], ev.donors(solution))
mixing = {}
for covariate in covariates:
  y = solution.obs[covariate].astype(str).to_numpy()
  score = ev.calibrated_f1(y, ev.predict_categorical(neighbourhoods, y))
  mixing[covariate] = None if score is None else 1 - score
  print(f"{covariate}: mixing {mixing[covariate]}", flush=True)

print(">> Write output", flush=True)
values = [m for m in mixing.values() if m is not None]
ev.write_score(par["output"], aggregated, "knn_batch", {"all": float(np.mean(values)) if values else None}, per_covariate=mixing)
