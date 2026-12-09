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
  "name": "knn_batch_excess",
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
labels = solution.obs["label"].astype(str).to_numpy()
rng = np.random.default_rng(par["seed"])

print(f">> Compare how well the technical variables are predicted with {par['n_permutations']} shuffles within each label", flush=True)
neighbourhoods = ev.neighbours(ev.euclidean_distances(X), par["n_neighbors"], ev.donors(solution))
per_covariate = {}
for covariate in covariates:
  y = solution.obs[covariate].astype(str).to_numpy()
  observed = ev.calibrated_f1(y, ev.predict_categorical(neighbourhoods, y), clip=False)
  if observed is None:
    continue
  null = ev.within_label_null(neighbourhoods, y, labels, par["n_permutations"], rng)
  per_covariate[covariate] = {
    "excess": observed - float(null.mean()),
    "observed": observed,
    "null_mean": float(null.mean()),
    "p_value": float((1 + (null >= observed).sum()) / (1 + len(null))),
  }
  print(f"{covariate}: {per_covariate[covariate]}", flush=True)

print(">> Write output", flush=True)
excesses = [c["excess"] for c in per_covariate.values()]
ev.write_score(
  par["output"], aggregated, "knn_batch_excess", {"all": float(np.mean(excesses)) if excesses else None},
  per_covariate=per_covariate,
)
