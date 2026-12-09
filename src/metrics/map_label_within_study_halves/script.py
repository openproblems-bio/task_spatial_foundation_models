import sys

import numpy as np

## VIASH START
par = {
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "input_aggregated": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/aggregated.anndata.zarr",
  "output": "output.json",
  "n_neighbors": 3,
  "n_permutations": 200,
  "seed": 0,
}
meta = {
  "name": "map_label_within_study_halves",
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
import evaluation as ev

print(">> Read input", flush=True)
solution, aggregated = ev.read_inputs(par)
ev.require(solution, "label_within_study", "fewer than 3 studies with every label and 4 donors")
study = ev.studies(solution)
y = solution.obs["label"].astype(str).to_numpy()
donors = ev.donors(solution)
rng = np.random.default_rng(par["seed"])
log = ev.PreprocessingLog()

print(">> In each held-out half, rank the samples of other donors in the same study around each sample", flush=True)
per_split, details = {}, {}
for name, held_out, X, _, spec in ev.halves(solution, aggregated):
  distances = ev.preprocessed_distances(X, spec, log)
  per_split[name], details[name] = ev.map_score(
    distances, donors[held_out], y[held_out], strata=study[held_out], null_strata=study[held_out],
    k_spare=par["n_neighbors"], rng=rng, n_permutations=par["n_permutations"],
  )

print(">> Write output", flush=True)
ev.write_score(
  par["output"], aggregated, meta["name"], per_split,
  **ev.mean_extras(details), per_split_details=details, preprocessing=log.extras(),
  # an aggregation that learns from the labels was trained on this label
  supervised=ev.supervised(aggregated),
)
