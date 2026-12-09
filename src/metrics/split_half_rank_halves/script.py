import sys

import numpy as np

## VIASH START
par = {
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "input_aggregated": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/aggregated_perturbed.anndata.zarr",
  "output": "output.json",
}
meta = {
  "name": "split_half_rank_halves",
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
import evaluation as ev

print(">> Read input", flush=True)
solution, aggregated = ev.read_inputs(par)
rows = ev.copies(aggregated, solution)
if "h1" not in rows or "h2" not in rows:
  ev.not_applicable("the representations have no halves of the samples (`__h1`, `__h2`)")
X_all = np.asarray(aggregated.obsm["X_emb"], dtype=np.float64)
spec = ev.representation_spec(aggregated)
donors = ev.donors(solution)
labels = solution.obs["label"].astype(str).to_numpy()
log = ev.PreprocessingLog()

print(">> In each held-out half, rank the twin of each half-sample among the half-samples of other donors", flush=True)
per_split, details = {}, {}
for repeat in range(int(solution.uns["split_repeats"])):
  half_of = solution.obs[f"half_{repeat}"].to_numpy()
  for half in (0, 1):
    samples = [s for s in np.flatnonzero(half_of == half) if s in rows["h1"] and s in rows["h2"]]
    if len(samples) < 2:
      continue
    # the pool: both halves of each held-out sample
    pool = np.array([rows[part][s] for s in samples for part in ("h1", "h2")])
    sample_of = np.repeat(samples, 2)
    distances = ev.preprocessed_distances(X_all[pool], spec, log)
    scores, nearest, twin_distances = [], [], []
    for i in range(len(pool)):
      twin = i + 1 if i % 2 == 0 else i - 1
      candidates = np.flatnonzero(donors[sample_of] != donors[sample_of[i]])
      score, top = ev.target_rank(distances[i], twin, np.append(candidates, twin))
      if score is not None:
        scores.append(score)
        nearest.append(top)
        twin_distances.append(distances[i, twin])
    other_donor = donors[sample_of][:, None] != donors[sample_of][None, :]
    label_of = labels[sample_of]
    same_label = other_donor & (label_of[:, None] == label_of[None, :])
    name = f"split_{repeat}_{half}"
    per_split[name] = ev.mean_or_none(scores)
    between = np.median(distances[other_donor]) if other_donor.any() else 0
    between_same_label = np.median(distances[same_label]) if same_label.any() else 0
    details[name] = {
      "top_1_rate": ev.mean_or_none(nearest),
      "split_half_ratio": float(np.median(twin_distances) / between) if between > 0 and twin_distances else None,
      "split_half_ratio_same_label": float(np.median(twin_distances) / between_same_label) if between_same_label > 0 and twin_distances else None,
      "n_queries": len(scores),
    }

print(">> Write output", flush=True)
ev.write_score(
  par["output"], aggregated, meta["name"], per_split,
  **ev.mean_extras(details), per_split_details=details, preprocessing=log.extras(),
)
