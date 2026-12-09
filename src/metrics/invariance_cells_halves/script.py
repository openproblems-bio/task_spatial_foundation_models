import sys

import numpy as np

## VIASH START
par = {
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "input_aggregated": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/aggregated_perturbed.anndata.zarr",
  "output": "output.json",
  "n_cells": 100,
}
meta = {
  "name": "invariance_cells_halves",
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
import evaluation as ev

print(">> Read input", flush=True)
solution, aggregated = ev.read_inputs(par)
rows = ev.copies(aggregated, solution)
sizes = sorted(int(kind[3:]) for kind in rows if kind.startswith("sub"))
if f"sub{par['n_cells']}" not in rows:
  ev.not_applicable(f"the representations have no subsamples of {par['n_cells']} cells (`__sub{par['n_cells']}`)")
X_all = np.asarray(aggregated.obsm["X_emb"], dtype=np.float64)
spec = ev.representation_spec(aggregated)
donors = ev.donors(solution)
log = ev.PreprocessingLog()

print(f">> In each held-out half, rank the sample of each subsample of {sizes} cells among the samples", flush=True)
curve = {n: {} for n in sizes}
for repeat in range(int(solution.uns["split_repeats"])):
  half_of = solution.obs[f"half_{repeat}"].to_numpy()
  for half in (0, 1):
    samples = np.array([s for s in np.flatnonzero(half_of == half) if s in rows["original"]])
    if len(samples) < 2:
      continue
    preprocessor = ev.Preprocessor(**spec).fit(X_all[[rows["original"][s] for s in samples]])
    log.add(preprocessor)
    originals = preprocessor.transform(X_all[[rows["original"][s] for s in samples]])
    for n in sizes:
      scores = []
      for i, s in enumerate(samples):
        if s not in rows[f"sub{n}"]:
          continue
        copy = preprocessor.transform(X_all[[rows[f"sub{n}"][s]]])
        distances = np.sqrt(((originals - copy) ** 2).sum(axis=1))
        candidates = np.flatnonzero((donors[samples] != donors[s]) | (samples == s))
        score, _ = ev.target_rank(distances, i, candidates)
        if score is not None:
          scores.append(score)
      curve[n][f"split_{repeat}_{half}"] = ev.mean_or_none(scores)

print(">> Write output", flush=True)
ev.write_score(
  par["output"], aggregated, meta["name"], curve[par["n_cells"]],
  curve={str(n): ev.mean_or_none(values.values()) for n, values in curve.items()},
  per_split_curve={str(n): values for n, values in curve.items()}, preprocessing=log.extras(),
)
