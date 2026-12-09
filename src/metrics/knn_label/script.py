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
  "name": "knn_label",
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
import evaluation as ev

print(">> Read input", flush=True)
solution, aggregated = ev.read_inputs(par)
X = np.asarray(aggregated[solution.obs_names].obsm["X_emb"], dtype=np.float64)
y = solution.obs["label"].astype(str).to_numpy()
print(f"{len(y)} samples, labels: {dict(zip(*np.unique(y, return_counts=True)))}", flush=True)

print(f">> Predict the label of each sample from its {par['n_neighbors']} nearest samples of other donors", flush=True)
neighbourhoods = ev.neighbours(ev.euclidean_distances(X), par["n_neighbors"], ev.donors(solution))
score = ev.calibrated_f1(y, ev.predict_categorical(neighbourhoods, y))

print(">> Write output", flush=True)
ev.write_score(par["output"], aggregated, "knn_label", {"all": score})
