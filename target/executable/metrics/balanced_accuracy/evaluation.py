"""Shared steps of the metrics: reading the inputs and the splits of the solution, the
preprocessing of the representations, the ranking and neighbour scores with their
permutation nulls, the probes, and writing the score.

Every metric preprocesses the representations the same way (`Preprocessor`), fitted on
the data it learns from: the training folds of a probe, or the pool of samples a ranking
score is computed in. Categorical targets are scored by the mean average precision at R
(mAP@R) of the samples of other donors ranked by distance, and ordinal and continuous
targets by the mean value of the nearest samples of other donors. Each score is corrected
for chance with a null of permuted targets, within the strata the metric conditions on.

The 5-nearest-neighbour vote scored by the macro F1 score of SPARE (Shitov, Moghareh
Dehkordi & Luecken 2025, `patpy.tl.evaluation`) is kept as an extra field, for
comparison.
"""

import json
import re
import sys
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scipy.spatial.distance
import scipy.stats
import sklearn.base
import sklearn.decomposition
import sklearn.linear_model
import sklearn.metrics
import sklearn.model_selection
import sklearn.pipeline

# with few samples, a label can have fewer groups than there are folds
warnings.filterwarnings("ignore", message="The least populated class in y")

N_PERMUTATIONS = 200


def read_inputs(par):
  """The solution and the sample representations, which must cover the same samples."""
  solution = ad.read_zarr(par["input_solution"])
  aggregated = ad.read_zarr(par["input_aggregated"])
  if not supervised(aggregated):
    missing = set(solution.obs_names) - set(aggregated.obs_names)
    assert not missing, f"the sample representations lack samples {sorted(missing)}"
  return solution, aggregated


def supervised(aggregated):
  """Whether the representations come from an aggregation that learns from the labels,
  such as AB-MIL, which stored its held-out outputs per split instead."""
  return "splits" in aggregated.uns


def not_applicable(reason):
  """Stop with the OpenProblems exit code for a metric that does not apply to a dataset."""
  print(f"NON-APPLICABLE ERROR: {reason}", flush=True)
  sys.exit(99)


def applicable(solution, key):
  """Whether the dataset passed the threshold `key` of `process_dataset`. A solution made
  before the thresholds existed passes them all."""
  return bool(dict(solution.uns.get("applicability", {})).get(key, True))


def require(solution, key, reason):
  if not applicable(solution, key):
    not_applicable(reason)


def strings(values):
  """Strings read back from zarr can be of numpy's variable-width string type, which does
  not cast to a fixed-width one, so they are converted one by one."""
  return np.array([str(v) for v in values], dtype=object)


def donors(solution):
  """The donor of each sample; each sample is its own donor if the solution has none."""
  if "donor_id" in solution.obs:
    return solution.obs["donor_id"].astype(str).to_numpy()
  return solution.obs_names.to_numpy()


def studies(solution):
  """The study of each sample; a single study if the solution has none."""
  if "study" in solution.obs:
    return solution.obs["study"].astype(str).to_numpy()
  return np.repeat("all", solution.n_obs)


def cv_groups(solution):
  """The groups the cross-validation folds keep together: studies, or donors."""
  if "cv_group" in solution.obs:
    return solution.obs["cv_group"].astype(str).to_numpy()
  return donors(solution)


# -- the representations and their preprocessing --


def representation_spec(aggregated):
  """How to preprocess a representation: its kind and its feature blocks, if any."""
  uns = aggregated.uns
  blocks = None
  if "feature_block_starts" in uns:
    blocks = [(int(s), int(e)) for s, e in zip(uns["feature_block_starts"], uns["feature_block_ends"])]
  return {"kind": str(uns.get("representation_kind", "features")), "blocks": blocks}


class Preprocessor(sklearn.base.BaseEstimator, sklearn.base.TransformerMixin):
  """The preprocessing of a representation before any fit or distance: drop the features
  that do not vary, z-score the others, give each declared block of features the same
  weight (divide it by the square root of its number of features), and project on the
  first `min(max_components, number of features, number of samples - 1)` principal
  components, without whitening.

  A representation of `coordinates`, such as the output of GloScope (multidimensional
  scaling) or MOFA (factors), is only centered and projected: the scale of each coordinate
  carries the distances. Without any feature that varies, every sample gets the same
  value, 0.
  """

  def __init__(self, kind="features", blocks=None, max_components=50):
    self.kind = kind
    self.blocks = blocks
    self.max_components = max_components

  def fit(self, X, y=None):
    X = np.asarray(X, dtype=np.float64)
    self.mean_ = X.mean(axis=0)
    if self.kind == "coordinates":
      self.keep_ = np.ones(X.shape[1], dtype=bool)
      self.scale_ = np.ones(X.shape[1])
    else:
      std = X.std(axis=0)
      self.keep_ = std >= 1e-8
      self.scale_ = np.where(self.keep_, std, 1.0)
      if self.blocks:
        # each block weighs as much as one feature, however many features it has
        weight = np.ones(X.shape[1])
        for start, end in self.blocks:
          n_kept = self.keep_[start:end].sum()
          if n_kept > 0:
            weight[start:end] = 1 / np.sqrt(n_kept)
        self.scale_ = self.scale_ / weight
    Z = self._scale(X)
    self.n_components_ = int(min(self.max_components, Z.shape[1], len(X) - 1))
    self.pca_ = None
    self.variance_explained_ = 0.0
    if self.n_components_ >= 1:
      self.pca_ = sklearn.decomposition.PCA(n_components=self.n_components_, svd_solver="full").fit(Z)
      self.variance_explained_ = float(self.pca_.explained_variance_ratio_.sum())
    else:
      self.n_components_ = 0
    return self

  def _scale(self, X):
    return ((X - self.mean_) / self.scale_)[:, self.keep_]

  def transform(self, X):
    X = np.asarray(X, dtype=np.float64)
    if self.pca_ is None:
      return np.zeros((len(X), 1))
    return self.pca_.transform(self._scale(X))


class PreprocessingLog:
  """The number of components and the variance they explain, over all fits of a metric."""

  def __init__(self):
    self.n_components, self.variance_explained = [], []

  def add(self, preprocessor):
    self.n_components.append(preprocessor.n_components_)
    self.variance_explained.append(preprocessor.variance_explained_)

  def extras(self):
    if not self.n_components:
      return {}
    return {
      "n_components": float(np.mean(self.n_components)),
      "variance_explained": float(np.mean(self.variance_explained)),
    }


def preprocessed_distances(X, spec, log=None):
  """The Euclidean distances between the rows of `X`, after the preprocessing fitted on
  them."""
  preprocessor = Preprocessor(**spec).fit(X)
  if log is not None:
    log.add(preprocessor)
  return scipy.spatial.distance.squareform(scipy.spatial.distance.pdist(preprocessor.transform(X)))


# -- the held-out halves --


def halves(solution, aggregated):
  """The held-out halves: for each split, its name, the positions of its held-out samples in
  the solution, their representations, the held-out predictions of an aggregation that
  learns from the labels (None otherwise), and how to preprocess the representations.

  An aggregation that learns from the labels, such as AB-MIL, stored one embedding of the
  held-out samples per split, from a model trained on the other half. Any other aggregation
  has a single representation, of which the held-out samples are taken.
  """
  position = {sample: i for i, sample in enumerate(solution.obs_names)}
  if supervised(aggregated):
    for name, split in sorted(aggregated.uns["splits"].items()):
      held_out = np.array([position[str(s)] for s in split["held_out"]])
      yield name, held_out, np.asarray(split["embedding"], dtype=np.float64), strings(split["predictions"]), {"kind": "features", "blocks": None}
    return
  assert "split_repeats" in solution.uns, "the solution has no halves: rerun process_dataset"
  X = np.asarray(aggregated[solution.obs_names].obsm["X_emb"], dtype=np.float64)
  spec = representation_spec(aggregated)
  for repeat in range(int(solution.uns["split_repeats"])):
    half_of = solution.obs[f"half_{repeat}"].to_numpy()
    for half in (0, 1):
      held_out = np.flatnonzero(half_of == half)
      yield f"split_{repeat}_{half}", held_out, X[held_out], None, spec


# -- ranking of the samples of other donors, and the mAP@R --


def ranked_candidates(distances, donors, strata=None, keep=None):
  """For each sample (query), the samples it is compared with (candidates), nearest first:
  those of other donors, of the same stratum if `strata` is given, and with a known value
  if `keep` is given.

  Returns the candidates as a matrix of positions, one row per query, padded with -1, and
  their distances (inf for the padding)."""
  n = len(distances)
  eligible = donors[None, :] != donors[:, None]
  if strata is not None:
    eligible &= strata[None, :] == strata[:, None]
  if keep is not None:
    eligible &= keep[None, :]
  masked = np.where(eligible, distances, np.inf)
  candidates = np.argsort(masked, axis=1, kind="stable")
  candidate_distances = np.take_along_axis(masked, candidates, axis=1)
  valid = np.isfinite(candidate_distances)
  width = int(valid.sum(axis=1).max()) if n else 0
  return np.where(valid, candidates, -1)[:, :width], candidate_distances[:, :width]


class Ties:
  """The groups of candidates at the same distance from a query, whose order is arbitrary.
  A score is computed as its expected value over all orders of the tied candidates, so that
  it does not depend on how ties are broken: a representation without information ties all
  candidates."""

  def __init__(self, candidate_distances):
    n, width = candidate_distances.shape
    new = np.ones((n, width), dtype=bool)
    new[:, 1:] = candidate_distances[:, 1:] != candidate_distances[:, :-1]
    positions = np.broadcast_to(np.arange(width), (n, width))
    # the first position of the group of each candidate, its group (unique over the rows),
    # the size of its group, and its rank (from 1)
    self.start = np.maximum.accumulate(np.where(new, positions, 0), axis=1)
    self.group = np.cumsum(new, axis=1) - 1 + np.arange(n)[:, None] * width
    self.size = np.bincount(self.group.ravel(), minlength=n * width)[self.group]
    self.rank = positions + 1

  def group_sum(self, values):
    """The sum of `values` over the group of each candidate."""
    return np.bincount(self.group.ravel(), weights=values.ravel().astype(float), minlength=self.group.size)[self.group]


def map_at_r(candidates, ties, codes, queries):
  """The macro mAP@R of a categorical target, as integer codes (-1 for missing). For each
  query, R is the number of its candidates of its own class, and AP@R the mean over the
  first R candidates of the precision at each one of its class. A query with R < 2 is
  skipped. The AP@R are averaged within each class, then over the classes.

  Tied candidates count with their expected value over all their orders (McSherry & Najork
  2008): a candidate at position j of a group of g tied candidates, m of them of the
  query's class, with t candidates of the class before the group, adds
  (m / g) (t + 1 + (j - 1) (m - 1) / (g - 1)) / rank.

  Returns the mAP@R (None without any query) and the queries used."""
  valid = candidates >= 0
  match = valid & (np.where(valid, codes[np.maximum(candidates, 0)], -2) == codes[:, None])
  R = match.sum(axis=1)
  used = queries & (R >= 2) & (codes >= 0)
  if not used.any():
    return None, used
  m = ties.group_sum(match)
  before = np.take_along_axis(np.cumsum(match, axis=1) - match, ties.start, axis=1)
  g = ties.size
  j = ties.rank - ties.start
  pairs = np.where(g > 1, (m - 1) / np.maximum(g - 1, 1), 0)
  expected = (m / g) * (before + 1 + (j - 1) * pairs) / ties.rank
  ap = (expected * (ties.rank <= R[:, None])).sum(axis=1) / np.maximum(R, 1)
  per_class = [ap[used & (codes == c)].mean() for c in np.unique(codes[used])]
  return float(np.mean(per_class)), used


class Shuffler:
  """Shuffles the values of a target among the samples of each stratum that have one, for a
  permutation null. Between donors: the samples of a donor that share a value are shuffled as
  one unit, so that the null keeps them alike, as the label and most clinical variables are in
  the data (a donor whose samples differ is shuffled sample by sample). Shuffling single
  samples would break that, and as the samples of the donor of a sample are never compared
  with it, bias the null."""

  def __init__(self, values, strata, keep, donors=None):
    self.values = values
    donors = donors if donors is not None else np.arange(len(values))
    self.units = []
    for stratum in np.unique(strata[keep]):
      in_stratum = np.flatnonzero(keep & (strata == stratum))
      units = []
      for donor in np.unique(donors[in_stratum]):
        members = in_stratum[donors[in_stratum] == donor]
        if len({str(v) for v in values[members]}) == 1:
          units.append(members)
        else:
          units.extend(members[:, None])
      self.units.append(units)

  def draw(self, rng):
    shuffled = self.values.copy()
    for units in self.units:
      for unit, source in zip(units, rng.permutation(len(units))):
        shuffled[unit] = self.values[units[source][0]]
    return shuffled


def null_summary(observed, null):
  """The mean and standard deviation of the null and the permutation p-value of the
  observed value (the fraction of permutations at least as high)."""
  null = np.asarray([v for v in null if v is not None], dtype=float)
  if observed is None or len(null) == 0:
    return {"null_mean": None, "null_sd": None, "p_value": None}
  return {
    "null_mean": float(null.mean()),
    "null_sd": float(null.std()),
    "p_value": float((1 + (null >= observed - 1e-12).sum()) / (1 + len(null))),
  }


def categorical_codes(values):
  """Integer codes of a categorical target, -1 where it is missing."""
  values = pd.Series(np.asarray(values, dtype=object))
  known = (values.notna() & (values.astype(str) != "nan")).to_numpy()
  codes = np.full(len(values), -1)
  codes[known] = pd.factorize(values[known].astype(str), sort=True)[0]
  return codes


def map_score(distances, donors, values, strata=None, null_strata=None, k_spare=5, rng=None, n_permutations=N_PERMUTATIONS):
  """The mAP@R of a categorical target, corrected for chance:
  (mAP@R - mean null mAP@R) / (1 - mean null mAP@R), unclipped, with the null from the
  target permuted within `null_strata` (all samples if None). Candidates are of other
  donors, and of the same stratum if `strata` is given.

  Returns the score (None if no query could be scored) and its extras: the raw mAP@R, the
  null, the number of queries used, and the k-nearest-neighbour vote scored as in SPARE."""
  rng = rng if rng is not None else np.random.default_rng(0)
  codes = categorical_codes(values)
  keep = codes >= 0
  candidates, candidate_distances = ranked_candidates(distances, donors, strata, keep)
  ties = Ties(candidate_distances)
  observed, used = map_at_r(candidates, ties, codes, keep)
  null_strata = null_strata if null_strata is not None else np.zeros(len(codes), dtype=int)
  shuffler = Shuffler(codes, null_strata, keep, donors)
  null = [map_at_r(candidates, ties, shuffler.draw(rng), keep)[0] for _ in range(n_permutations)]
  summary = null_summary(observed, null)
  score = None
  if observed is not None and summary["null_mean"] is not None and summary["null_mean"] < 1:
    score = (observed - summary["null_mean"]) / (1 - summary["null_mean"])
  extras = {
    "raw": observed,
    **summary,
    "n_queries": int(used.sum()),
    "spare_f1": spare_f1(candidates, candidate_distances, codes, keep, k_spare),
  }
  if strata is not None:
    extras["n_strata"] = int(len(np.unique(strata[used])))
  return score, extras


def spare_f1(candidates, candidate_distances, codes, keep, k):
  """The k-nearest-neighbour vote of SPARE: the class with the most weight among the k
  nearest candidates, weighted by 1 / distance (or only those at distance 0, if any), scored
  by the macro F1 score rescaled so that 1 / (number of classes) is 0, clipped to [0, 1]."""
  predictions = np.full(len(codes), -1)
  for i in np.flatnonzero(keep):
    present = candidates[i, :k] >= 0
    if not present.any():
      continue
    nearest, d = candidates[i, :k][present], candidate_distances[i, :k][present]
    weights = (d == 0).astype(float) if (d == 0).any() else 1 / d
    classes = np.unique(codes[nearest])
    predictions[i] = classes[np.argmax([weights[codes[nearest] == c].sum() for c in classes])]
  scored = predictions >= 0
  n_classes = len(np.unique(codes[scored]))
  if n_classes < 2:
    return None
  f1 = sklearn.metrics.f1_score(codes[scored], predictions[scored], average="macro")
  return float(np.clip((f1 - 1 / n_classes) / (1 - 1 / n_classes), 0, 1))


# -- the mean value of the nearest samples, for ordinal and continuous targets --


def ordinal_c_index(levels, scores):
  """Over all pairs of samples with different levels: 1 if their scores are ordered as
  their levels, 0.5 if their scores tie, 0 otherwise. 0.5 is chance. None without pairs."""
  levels, scores = np.asarray(levels, dtype=float), np.asarray(scores, dtype=float)
  higher = levels[:, None] > levels[None, :]
  n_pairs = higher.sum()
  if n_pairs == 0:
    return None
  difference = scores[:, None] - scores[None, :]
  return float(((difference[higher] > 0).sum() + 0.5 * (difference[higher] == 0).sum()) / n_pairs)


def rank_score(y, prediction, kind):
  """How well `prediction` orders `y`: the signed Spearman correlation for a continuous
  target, 2 C - 1 with the ordinal C-index for an ordinal one; 0 is chance."""
  if len(y) < 3:
    return None
  if kind == "ordinal":
    c = ordinal_c_index(y, prediction)
    return None if c is None else 2 * c - 1
  rho = scipy.stats.spearmanr(y, prediction).statistic
  return 0.0 if np.isnan(rho) else float(rho)


def neighbour_weights(candidate_distances, k):
  """The weight of each candidate in the mean of the k nearest: 1 for those nearer than the
  k-th, and the rest of k shared equally by those tied with it (their expected weight over
  all orders of the ties)."""
  d_k = candidate_distances[:, k - 1][:, None]
  nearer = candidate_distances < d_k
  tied = candidate_distances == d_k
  share = (k - nearer.sum(axis=1)) / np.maximum(tied.sum(axis=1), 1)
  return nearer + tied * share[:, None]


def neighbour_mean_score(distances, donors, values, kind, strata=None, null_strata=None, k=5, rng=None, n_permutations=N_PERMUTATIONS):
  """How well the mean value of the k nearest samples of other donors (of the same stratum
  if `strata` is given) orders the value of each sample, minus the mean of the same score
  with the values permuted within `null_strata`. A sample with fewer than k candidates with
  a value is skipped. `values` are numbers (ordinal levels as integer codes), NaN if
  missing."""
  rng = rng if rng is not None else np.random.default_rng(0)
  values = np.asarray(values, dtype=float)
  keep = ~np.isnan(values)
  candidates, candidate_distances = ranked_candidates(distances, donors, strata, keep)
  # candidates are padded at the end, so a sample with a k-th candidate has k of them
  queries = keep & (candidates[:, k - 1] >= 0) if candidates.shape[1] >= k else np.zeros(len(values), dtype=bool)
  if queries.sum() < 3:
    return None, {"raw": None, "null_mean": None, "null_sd": None, "p_value": None, "n_queries": int(queries.sum())}
  nearest = np.maximum(candidates[queries], 0)
  weights = neighbour_weights(candidate_distances[queries], k)

  def score(v):
    return rank_score(v[queries], (weights * v[nearest]).sum(axis=1) / k, kind)

  observed = score(values)
  null_strata = null_strata if null_strata is not None else np.zeros(len(values), dtype=int)
  shuffler = Shuffler(values, null_strata, keep, donors)
  null = [score(shuffler.draw(rng)) for _ in range(n_permutations)]
  summary = null_summary(observed, null)
  value = None if observed is None or summary["null_mean"] is None else observed - summary["null_mean"]
  return value, {"raw": observed, **summary, "n_queries": int(queries.sum())}


# -- the cross-validation folds and the probes --


def cv_splits(solution):
  """For each repeat of the cross-validation, the fold of each sample."""
  assert "cv_repeats" in solution.uns, "the solution has no cross-validation folds: rerun process_dataset"
  for repeat in range(int(solution.uns["cv_repeats"])):
    yield repeat, solution.obs[f"cv_{repeat}"].to_numpy()


REGULARIZATION = [1e-3, 1e-2, 1e-1, 1, 10, 100, 1000]


def inner_cv(y, groups, n_splits=3, seed=0):
  """The inner cross-validation of a probe, grouped as the outer one, or None if a class has
  fewer than 2 groups."""
  n_groups = min(len(np.unique(groups[y == c])) for c in np.unique(y))
  n_splits = min(n_splits, n_groups)
  if n_splits < 2:
    return None
  return sklearn.model_selection.StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def fit_classifier(X, y, groups, spec, log=None, seed=0):
  """The preprocessing and an L2-regularized logistic regression with balanced class
  weights, with C chosen by an inner cross-validation grouped as the outer one (C = 1 if
  there are too few groups). Without a second class, None."""
  if len(np.unique(y)) < 2:
    return None

  def pipeline(C=1.0):
    return sklearn.pipeline.make_pipeline(
      Preprocessor(**spec),
      sklearn.linear_model.LogisticRegression(C=C, class_weight="balanced", max_iter=2000),
    )

  cv = inner_cv(y, groups, seed=seed)
  if cv is None:
    model = pipeline().fit(X, y)
  else:
    search = sklearn.model_selection.GridSearchCV(
      pipeline(), {"logisticregression__C": REGULARIZATION}, cv=cv, scoring="balanced_accuracy"
    )
    model = search.fit(X, y, groups=groups).best_estimator_
  if log is not None:
    log.add(model[0])
  return model


def classifier_probabilities(model, X, y_train, classes):
  """The probability of each of `classes` for the rows of `X`; a model fitted on a single
  class gives it probability 1."""
  probabilities = np.zeros((len(X), len(classes)))
  if model is None:
    probabilities[:, list(classes).index(np.unique(y_train)[0])] = 1
    return probabilities
  for j, c in enumerate(model.classes_):
    probabilities[:, list(classes).index(c)] = model.predict_proba(X)[:, j]
  return probabilities


def classification_scores(y, probabilities, classes, study=None):
  """The balanced accuracy of the most probable class and the macro one-vs-rest AUROC, and
  the balanced accuracy within each study that has at least two classes."""
  classes = np.asarray(classes)
  predictions = classes[np.argmax(probabilities, axis=1)]
  scores = {"balanced_accuracy": float(sklearn.metrics.balanced_accuracy_score(y, predictions))}
  present = np.isin(classes, np.unique(y))
  if present.sum() == 2 and len(classes) == 2:
    scores["auroc"] = float(sklearn.metrics.roc_auc_score(y == classes[1], probabilities[:, 1]))
  elif present.sum() >= 2:
    p = probabilities[:, present]
    p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    scores["auroc"] = float(sklearn.metrics.roc_auc_score(y, p, multi_class="ovr", average="macro", labels=classes[present]))
  if study is not None:
    scores["per_study"] = {
      str(s): float(sklearn.metrics.balanced_accuracy_score(y[study == s], predictions[study == s]))
      for s in np.unique(study)
      if len(np.unique(y[study == s])) >= 2
    }
  return scores


def fit_regressor(X, y, spec, log=None):
  """The preprocessing and a ridge regression, with its penalty chosen by efficient
  leave-one-out cross-validation."""
  model = sklearn.pipeline.make_pipeline(Preprocessor(**spec), sklearn.linear_model.RidgeCV(alphas=np.logspace(-3, 3, 13)))
  model.fit(X, y)
  if log is not None:
    log.add(model[0])
  return model


def out_of_fold_classifier(X, y, solution, spec, log=None, seed=0):
  """For each repeat of the cross-validation, the probability of each class for every
  sample with a value of `y` (None for missing), from a classifier trained on the other
  folds. Returns the classes and, per repeat, the probabilities and the fold of each
  sample."""
  known = np.array([v is not None and v == v for v in y], dtype=bool)
  y = strings(np.where(known, y, ""))
  classes = np.unique(y[known])
  groups = cv_groups(solution)
  results = []
  for repeat, fold_of in cv_splits(solution):
    probabilities = np.full((len(y), len(classes)), np.nan)
    for fold in np.unique(fold_of):
      train, test = known & (fold_of != fold), known & (fold_of == fold)
      if not test.any() or not train.any():
        continue
      model = fit_classifier(X[train], y[train], groups[train], spec, log, seed=seed)
      probabilities[test] = classifier_probabilities(model, X[test], y[train], classes)
    results.append((repeat, probabilities, fold_of))
  return classes, known, y, results


def classifier_cv_scores(y, known, classes, results, study=None):
  """The scores of the out-of-fold probabilities, pooled over the folds of each repeat,
  then averaged over the repeats: the balanced accuracy (the value), the AUROC, the
  balanced accuracy of each fold and, with `study`, of each study."""
  per_repeat, per_fold, aurocs, per_study = {}, {}, [], []
  for repeat, probabilities, fold_of in results:
    scored = known & ~np.isnan(probabilities).any(axis=1)
    scores = classification_scores(y[scored], probabilities[scored], classes, None if study is None else study[scored])
    per_repeat[f"repeat_{repeat}"] = scores["balanced_accuracy"]
    aurocs.append(scores.get("auroc"))
    per_study.append(scores.get("per_study", {}))
    for fold in np.unique(fold_of[scored]):
      in_fold = scored & (fold_of == fold)
      predictions = classes[np.argmax(probabilities[in_fold], axis=1)]
      per_fold[f"repeat_{repeat}_fold_{fold}"] = float(sklearn.metrics.balanced_accuracy_score(y[in_fold], predictions))
  extras = {"auroc": mean_or_none(aurocs), "per_fold": per_fold}
  if study is not None:
    extras["per_study"] = {s: mean_or_none([p.get(s) for p in per_study]) for s in sorted({s for p in per_study for s in p})}
  return per_repeat, extras


def out_of_fold_regressor(X, y, solution, spec, log=None):
  """For each repeat of the cross-validation, the prediction of a ridge regression trained
  on the other folds, for every sample with a value of `y` (NaN otherwise), and the fold of
  each sample."""
  y = np.asarray(y, dtype=float)
  known = ~np.isnan(y)
  results = []
  for repeat, fold_of in cv_splits(solution):
    prediction = np.full(len(y), np.nan)
    for fold in np.unique(fold_of):
      train, test = known & (fold_of != fold), known & (fold_of == fold)
      if not test.any() or train.sum() < 3:
        continue
      prediction[test] = fit_regressor(X[train], y[train], spec, log).predict(X[test])
    results.append((repeat, prediction, fold_of))
  return results


def within_fold_null(truth, prediction, folds, score, rng, n_permutations=N_PERMUTATIONS):
  """The scores of pooled out-of-fold predictions with the truth shuffled within each fold.
  Each fold's predictions come from another model, and a model without information predicts
  the mean of its training folds, which is lower where its test fold is higher: pooled, such
  predictions order the samples against the truth. Shuffling within folds keeps that, so the
  null captures it."""
  null = []
  for _ in range(n_permutations):
    shuffled = truth.copy()
    for fold in np.unique(folds):
      members = np.flatnonzero(folds == fold)
      shuffled[members] = truth[rng.permutation(members)]
    null.append(score(shuffled, prediction))
  return np.array([v for v in null if v is not None], dtype=float)


def mean_extras(details):
  """The mean over the splits of each number in the extras of the splits."""
  keys = {key for extras in details.values() for key, value in extras.items() if isinstance(value, (int, float)) or value is None}
  return {key: mean_or_none([extras.get(key) for extras in details.values()]) for key in sorted(keys)}


# -- consistency: how near the representations of the same sample or donor are --


def copies(aggregated, solution):
  """The rows of the representations of the original samples, and of each kind of their
  perturbed copies (`<sample>__<kind>`, made by `data_processors/perturb_samples`): a
  mapping of each kind to the positions of the samples of the solution that have one, and
  their rows."""
  position = {sample: i for i, sample in enumerate(solution.obs_names)}
  rows = {}
  for row, name in enumerate(str(n) for n in aggregated.obs_names):
    # sample ids can contain "__" themselves, so the suffix is the part after the last one
    sample, separator, kind = name.rpartition("__")
    if separator and sample in position and (kind in ("h1", "h2") or re.fullmatch(r"sub\d+", kind)):
      rows.setdefault(kind, {})[position[sample]] = row
    elif name in position:
      rows.setdefault("original", {})[position[name]] = row
  return rows


def target_rank(distances, target, candidates):
  """How near the target is among the candidates (the target included), as 1 - U / (N - 1),
  with N the number of candidates and U the number of other candidates nearer than the
  target, ties counting half: 1 if it is the nearest, 0.5 by chance. Also the probability
  that it is the nearest, over all orders of the ties. None with fewer than 2 candidates."""
  others = candidates[candidates != target]
  if len(others) == 0:
    return None, None
  d = distances[target]
  nearer = (distances[others] < d).sum()
  tied = (distances[others] == d).sum()
  U = nearer + 0.5 * tied
  return float(1 - U / len(others)), float(nearer == 0) / (1 + tied)


def pairs(solution):
  """The complete pairs of a reference and a target sample: a table with the pair id and the
  positions of its two samples in the solution."""
  if "pair_id" not in solution.obs or "pair_role" not in solution.obs:
    return pd.DataFrame(columns=["pair_id", "reference", "target"])
  table = pd.DataFrame({
    "pair_id": solution.obs["pair_id"].astype(object).to_numpy(),
    "role": solution.obs["pair_role"].astype(object).to_numpy(),
    "position": np.arange(solution.n_obs),
  }).dropna()
  table = table.pivot_table(index="pair_id", columns="role", values="position", aggfunc="first")
  if not {"reference", "target"} <= set(table.columns):
    return pd.DataFrame(columns=["pair_id", "reference", "target"])
  table = table.dropna(subset=["reference", "target"]).astype(int).reset_index()
  return table[["pair_id", "reference", "target"]]


# -- writing the score --


def mean_or_none(values):
  values = [v for v in values if v is not None]
  return float(np.mean(values)) if values else None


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
    json.dump(output, f, indent=2, default=float)
