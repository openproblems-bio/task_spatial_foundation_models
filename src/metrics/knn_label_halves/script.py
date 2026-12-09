import sys

import numpy as np

## VIASH START
par = {
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "input_aggregated": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/aggregated.anndata.zarr",
  "output": "output.json",
  "n_neighbors": 5,
}
meta = {
  "name": "knn_label_halves",
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
import evaluation as ev

print(">> Read input", flush=True)
solution, aggregated = ev.read_inputs(par)
y_all = solution.obs["label"].astype(str).to_numpy()
donors = ev.donors(solution)

print(f">> In each held-out half, predict the label of each sample from its {par['n_neighbors']} nearest samples of other donors", flush=True)
per_split = {}
for name, held_out, X, _ in ev.halves(solution, aggregated):
  y = y_all[held_out]
  neighbourhoods = ev.neighbours(ev.euclidean_distances(X), par["n_neighbors"], donors[held_out])
  per_split[name] = ev.calibrated_f1(y, ev.predict_categorical(neighbourhoods, y))

print(">> Write output", flush=True)
# an aggregation that learns from the labels was trained on this label
ev.write_score(par["output"], aggregated, "knn_label_halves", per_split, supervised="splits" in aggregated.uns)
