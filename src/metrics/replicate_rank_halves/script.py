import sys

import numpy as np

## VIASH START
par = {
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "input_aggregated": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/aggregated.anndata.zarr",
  "output": "output.json",
  "replicate_group": None,
  "min_pairs": 10,
}
meta = {
  "name": "replicate_rank_halves",
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
import evaluation as ev

print(">> Read input", flush=True)
solution, aggregated = ev.read_inputs(par)
column = par["replicate_group"] or "replicate_group"
group = solution.obs[column].astype(str).to_numpy() if column in solution.obs else ev.donors(solution)
labels = solution.obs["label"].astype(str).to_numpy()
donors = ev.donors(solution)


def column_or(name, default):
  return solution.obs[name].astype(str).to_numpy() if name in solution.obs else default


# what tells two samples of a pair apart: their dataset (study and protocol) and assay, and
# the region of the tumor they were taken from
batch = column_or("batch", ev.studies(solution))
assay = column_or("assay", np.repeat("", solution.n_obs))
region = column_or("replicate_region", np.repeat("unspecified", solution.n_obs))


def pair_type(i, j):
  """The kind of replicate a pair of samples of the same label is: of different time points
  of the donor (different groups), of different datasets or assays, of the core and the
  border of the tumor, or of the same region."""
  if group[i] != group[j]:
    return "serial"
  if batch[i] != batch[j] or assay[i] != assay[j]:
    return "cross_study_or_assay"
  if {region[i], region[j]} == {"core", "border"}:
    return "core_vs_border"
  if region[i] == region[j] and region[i] != "possibly_normal":
    return "same_region"
  return "other"


related = ((group[:, None] == group[None, :]) | (donors[:, None] == donors[None, :])) & (labels[:, None] == labels[None, :])
np.fill_diagonal(related, False)
if not related.any():
  ev.not_applicable("no donor or group has two samples of the same label")
TYPES = ["same_region", "core_vs_border", "serial", "cross_study_or_assay", "other"]
log = ev.PreprocessingLog()

print(">> In each held-out half, rank the partner of each sample among the samples of the same label of other donors", flush=True)
per_type = {t: {} for t in TYPES}
details = {}
for name, held_out, X, _, spec in ev.halves(solution, aggregated):
  distances = ev.preprocessed_distances(X, spec, log)
  positions = np.arange(len(held_out))
  lab, don, stu = labels[held_out], donors[held_out], ev.studies(solution)[held_out]
  scores = {t: [] for t in TYPES}
  within_study = {t: [] for t in TYPES}
  nearest = {t: [] for t in TYPES}
  partner_distances = {t: [] for t in TYPES}
  for i in positions:
    for j in np.flatnonzero(related[held_out[i], held_out]):
      kind = pair_type(held_out[i], held_out[j])
      others = np.flatnonzero((lab == lab[i]) & (don != don[i]) & (positions != j))
      score, top = ev.target_rank(distances[i], j, np.append(others, j))
      if score is None:
        continue
      scores[kind].append(score)
      nearest[kind].append(top)
      partner_distances[kind].append(distances[i, j])
      score_study, _ = ev.target_rank(distances[i], j, np.append(others[stu[others] == stu[i]], j))
      within_study[kind].append(score_study)
  # the distance between samples of the same label of different donors, the end of the scale
  unrelated = (lab[:, None] == lab[None, :]) & (don[:, None] != don[None, :])
  baseline = float(np.median(distances[unrelated])) if unrelated.any() else None
  details[name] = {"median_distance_other_donors_same_label": baseline}
  for kind in TYPES:
    per_type[kind][name] = ev.mean_or_none(scores[kind])
    median = float(np.median(partner_distances[kind])) if partner_distances[kind] else None
    details[name][kind] = {
      "score": per_type[kind][name],
      "within_study": ev.mean_or_none(within_study[kind]),
      "top_1_rate": ev.mean_or_none(nearest[kind]),
      # ordered pairs, so each pair counts twice
      "n_pairs": len(scores[kind]) // 2,
      "median_distance": median,
      "distance_ratio": None if median is None or not baseline else median / baseline,
    }

n_splits = max(len(details), 1)
summary = {
  kind: {
    "score": ev.mean_or_none(per_type[kind].values()),
    **ev.mean_extras({n: d[kind] for n, d in details.items()}),
    "n_pairs_per_split": sum(d[kind]["n_pairs"] for d in details.values()) / n_splits,
  }
  for kind in TYPES
}
# the headline: replicates of the same region if there are enough of them, else the core and
# border of the same tumor, else all pairs
headline = next((k for k in ("same_region", "core_vs_border") if summary[k]["n_pairs_per_split"] >= par["min_pairs"]), None)
if headline is None:
  per_split = {n: ev.mean_or_none([v for k in TYPES for v in [per_type[k][n]] if v is not None]) for n in details}
else:
  per_split = per_type[headline]
print(f"headline: {headline or 'all pairs'}", flush=True)
for kind in TYPES:
  print(f"{kind}: {summary[kind]}", flush=True)

print(">> Write output", flush=True)
ev.write_score(
  par["output"], aggregated, meta["name"], per_split,
  headline_type=headline or "all",
  per_type=summary,
  median_distance_other_donors_same_label=ev.mean_or_none(d["median_distance_other_donors_same_label"] for d in details.values()),
  per_split_details=details, preprocessing=log.extras(), supervised=ev.supervised(aggregated),
)
