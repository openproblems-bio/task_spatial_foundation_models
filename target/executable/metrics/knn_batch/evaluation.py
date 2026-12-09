"""Shared steps of the metrics: reading the inputs, the held-out halves, nearest-neighbour
predictions and their scores, and writing the score.

The nearest-neighbour scores follow SPARE (Shitov, Moghareh Dehkordi & Luecken 2025,
`patpy.tl.evaluation`), except that a sample is never predicted from itself or from another
sample of its donor.
"""

import json

import anndata as ad
import numpy as np
import scipy.spatial.distance
import scipy.stats
import sklearn.metrics


def read_inputs(par):
  """The solution and the sample representations, which must cover the same samples."""
  solution = ad.read_zarr(par["input_solution"])
  aggregated = ad.read_zarr(par["input_aggregated"])
  if "splits" not in aggregated.uns:
    missing = set(solution.obs_names) - set(aggregated.obs_names)
    assert not missing, f"the sample representations lack samples {sorted(missing)}"
  return solution, aggregated


def donors(solution):
  """The donor of each sample; each sample is its own donor if the solution has none."""
  if "donor_id" in solution.obs:
    return solution.obs["donor_id"].astype(str).to_numpy()
  return solution.obs_names.to_numpy()


def halves(solution, aggregated):
  """The held-out halves: for each split, its name, the positions of its held-out samples in
  the solution, their representations, and the held-out predictions of an aggregation that
  learns from the labels (None otherwise).

  An aggregation that learns from the labels, such as AB-MIL, stored one embedding of the
  held-out samples per split, from a model trained on the other half. Any other aggregation
  has a single representation, of which the held-out samples are taken.
  """
  position = {sample: i for i, sample in enumerate(solution.obs_names)}
  if "splits" in aggregated.uns:
    for name, split in sorted(aggregated.uns["splits"].items()):
      # strings read back from zarr can be of numpy's variable-width string type, which
      # does not cast to a fixed-width one, so they are converted one by one
      held_out = np.array([position[str(s)] for s in split["held_out"]])
      predictions = np.array([str(p) for p in split["predictions"]])
      yield name, held_out, np.asarray(split["embedding"], dtype=np.float64), predictions
    return
  assert "split_repeats" in solution.uns, "the solution has no halves: rerun process_dataset"
  X = np.asarray(aggregated[solution.obs_names].obsm["X_emb"], dtype=np.float64)
  for repeat in range(int(solution.uns["split_repeats"])):
    half_of = solution.obs[f"half_{repeat}"].to_numpy()
    for half in (0, 1):
      held_out = np.flatnonzero(half_of == half)
      yield f"split_{repeat}_{half}", held_out, X[held_out], None


def euclidean_distances(X):
  """The Euclidean distances between the rows of `X`."""
  return scipy.spatial.distance.squareform(scipy.spatial.distance.pdist(X))


def neighbours(distances, n_neighbors, groups):
  """For each sample, its `n_neighbors` nearest samples that are not of its group (its donor),
  and their weights: 1 / distance, or only those at distance 0, equally, if there are any (as
  scikit-learn's `weights="distance"`). None for a sample without such neighbours."""
  result = []
  for i in range(len(distances)):
    others = np.flatnonzero(groups != groups[i])
    if len(others) == 0:
      result.append(None)
      continue
    nearest = others[np.argsort(distances[i, others], kind="stable")[:n_neighbors]]
    d = distances[i, nearest]
    result.append((nearest, (d == 0).astype(float) if (d == 0).any() else 1 / d))
  return result


def predict_categorical(neighbourhoods, y):
  """The weighted vote of the neighbours of each sample; a tie goes to the first value in
  sorted order. None for a sample without neighbours."""
  values = np.unique(y)
  predictions = np.full(len(y), None, dtype=object)
  for i, neighbourhood in enumerate(neighbourhoods):
    if neighbourhood is not None:
      nearest, weights = neighbourhood
      predictions[i] = values[int(np.argmax([weights[y[nearest] == v].sum() for v in values]))]
  return predictions


def predict_continuous(neighbourhoods, y):
  """The mean value of the neighbours of each sample; NaN for a sample without neighbours."""
  return np.array([np.nan if n is None else float(np.mean(y[n[0]])) for n in neighbourhoods])


def calibrated_f1(y_true, y_pred, clip=True):
  """The macro F1 score of the samples with a prediction, rescaled so that 0 is the score
  expected by chance (1 / number of values) and 1 is a perfect prediction; clipped to [0, 1]
  as in SPARE unless `clip` is False. None if no sample has a prediction."""
  scored = np.array([p is not None for p in y_pred])
  if not scored.any():
    return None
  y_true, y_pred = y_true[scored], y_pred[scored].astype(str)
  n_values = len(np.unique(y_true))
  if n_values < 2:
    return 0.0
  f1 = sklearn.metrics.f1_score(y_true, y_pred, average="macro")
  score = (f1 - 1 / n_values) / (1 - 1 / n_values)
  return float(np.clip(score, 0, 1)) if clip else float(score)


def spearman(y_true, y_pred):
  """The signed Spearman correlation of the samples with a prediction; 0 if it is undefined
  (constant predictions), None if no sample has a prediction."""
  scored = ~np.isnan(y_pred)
  if scored.sum() < 2:
    return None
  rho = scipy.stats.spearmanr(y_true[scored], y_pred[scored]).statistic
  return 0.0 if np.isnan(rho) else float(rho)


def measurable(y):
  """Whether a categorical variable can be predicted from neighbours: at least two of its
  values have at least 2 samples."""
  _, counts = np.unique(y, return_counts=True)
  return (counts >= 2).sum() >= 2


def within_label_null(neighbourhoods, y, labels, n_permutations, rng):
  """The chance-corrected macro F1 (unclipped) of predicting `y` from the neighbours, when the
  values of `y` are shuffled among the samples of the same label, for each permutation."""
  scores = []
  for _ in range(n_permutations):
    shuffled = y.copy()
    for label in np.unique(labels):
      members = np.flatnonzero(labels == label)
      shuffled[members] = rng.permutation(y[members])
    scores.append(calibrated_f1(shuffled, predict_categorical(neighbourhoods, shuffled), clip=False))
  return np.array(scores, dtype=float)


def write_score(path, aggregated, metric_id, per_split, **extra):
  """Write the mean of the scores of the splits as the metric value, with their standard
  deviation and the score of each split as extra fields. A split without a score is left out;
  if no split has one, the value is 0."""
  values = [v for v in per_split.values() if v is not None]
  if not values:
    print("WARNING: no split could be scored, e.g. too few held-out samples; the value is 0", flush=True)
  mean = float(np.mean(values)) if values else 0.0
  sd = float(np.std(values)) if values else 0.0
  print(f"{metric_id}: {mean:.3f} (SD {sd:.3f} over {len(values)} splits)", flush=True)
  output = {
    "dataset_id": aggregated.uns["dataset_id"],
    "normalization_id": aggregated.uns["normalization_id"],
    "method_id": aggregated.uns["method_id"],
    "aggregation_id": aggregated.uns["aggregation_id"],
    "metric_ids": [metric_id],
    "metric_values": [mean],
    "metric_sd": [sd],
    "per_split": per_split,
    **extra,
  }
  with open(path, "w") as f:
    json.dump(output, f, indent=2)
