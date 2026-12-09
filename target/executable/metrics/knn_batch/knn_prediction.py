"""Nearest-neighbour prediction of a variable of the samples from their distances, as in SPARE.

Shitov, Moghareh Dehkordi & Luecken (2025), "Benchmarking Sample Representations from Single-Cell
Data: Metrics for Biologically Meaningful Embeddings", following `patpy.tl.evaluation`, except that
a sample's own value is never used to predict it.
"""

import numpy as np
import scipy.spatial.distance
import sklearn.metrics


def euclidean_distances(X):
  """The Euclidean distances between the rows of `X`."""
  return scipy.spatial.distance.squareform(scipy.spatial.distance.pdist(X))


def predict_from_neighbours(distances, y, n_neighbors):
  """Predict the value of each sample from its `n_neighbors` nearest other samples.

  Each neighbour votes with weight 1 / distance; if some neighbours are at distance 0, only they
  vote, equally (as scikit-learn's `weights="distance"`). A tie goes to the first value in sorted
  order. A sample's own value is never used, also when all distances are equal.
  """
  n = len(y)
  k = min(n_neighbors, n - 1)
  values = np.unique(y)
  y_pred = np.empty(n, dtype=object)
  for i in range(n):
    others = np.delete(np.arange(n), i)
    nearest = others[np.argsort(distances[i, others], kind="stable")[:k]]
    d = distances[i, nearest]
    weights = (d == 0).astype(float) if (d == 0).any() else 1 / d
    votes = [weights[y[nearest] == value].sum() for value in values]
    y_pred[i] = values[int(np.argmax(votes))]
  return y_pred


def calibrated_f1(y_true, y_pred):
  """The macro F1 score, rescaled so that 0 is the score expected by chance (1 / number of values)
  and 1 is a perfect prediction, and clipped to [0, 1]."""
  n_values = len(np.unique(y_true))
  if n_values < 2:
    return 0.0
  f1 = sklearn.metrics.f1_score(y_true, y_pred.astype(str), average="macro")
  return float(np.clip((f1 - 1 / n_values) / (1 - 1 / n_values), 0, 1))
