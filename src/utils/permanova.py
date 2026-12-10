"""Variance partitioning of sample representations: PERMANOVA on Euclidean distances.

With Euclidean distances, the PERMANOVA R² of a set of covariates is the share of the total
variance of the representations (the trace of their covariance) that a linear model on those
covariates explains: the centered representations are projected onto the column space of the
covariates' design matrix (Anderson 2001; McArdle & Anderson 2001). Working with that
projection also gives the R² of one covariate conditional on others (partial R²).

The null distribution of a partial R² comes from shuffling the covariate. The shuffles keep
the samples of a donor together, and keep the conditioning covariates fixed: values are only
exchanged between donors (or samples) with the same values of the categorical conditioning
covariates.
"""

import numpy as np
import pandas as pd


def factor(X, distance="euclidean"):
  """A matrix F with F Fᵀ equal to the Gram matrix of the centered representations, of at
  most as many columns as rows. With `distance="cosine"` the representations are first scaled
  to unit length, so that squared Euclidean distances are 2 (1 − cosine similarity)."""
  X = np.asarray(X, dtype=np.float64)
  if distance == "cosine":
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.where(norms == 0, 1, norms)
  elif distance != "euclidean":
    raise ValueError(f"unknown distance {distance}")
  X = X - X.mean(axis=0)
  U, s, _ = np.linalg.svd(X, full_matrices=False)
  return U * s


def design(values, numeric):
  """The centered design matrix of one covariate: one standardized column for a numeric
  covariate (a linear trend), one indicator column per value for a categorical one."""
  values = np.asarray(values)
  if numeric:
    x = values.astype(np.float64)[:, None]
    x = x - x.mean()
    sd = x.std()
    return x / sd if sd > 0 else x
  _, codes = np.unique(values.astype(str), return_inverse=True)
  D = np.eye(codes.max() + 1)[codes]
  return D - D.mean(axis=0)


def basis(D):
  """An orthonormal basis of the column space of `D`."""
  if D.shape[1] == 0:
    return np.zeros((D.shape[0], 0))
  U, s, _ = np.linalg.svd(D, full_matrices=False)
  if s.max() == 0:
    return np.zeros((D.shape[0], 0))
  return U[:, s > s.max() * max(D.shape) * np.finfo(float).eps]


def residualize(M, Q):
  """`M` minus its projection onto the orthonormal columns of `Q`."""
  return M - Q @ (Q.T @ M)


def explained(F, Q):
  """The sum of squares of `F` explained by the orthonormal columns of `Q`."""
  return float(np.sum((Q.T @ F) ** 2))


def strata(conditioning, numeric, n):
  """The stratum of each of the `n` samples: its combination of values of the categorical
  conditioning covariates (a numeric covariate cannot define strata, so it is ignored here)."""
  columns = [np.asarray(v).astype(str) for v, is_numeric in zip(conditioning, numeric) if not is_numeric]
  if not columns:
    return np.zeros(n, dtype=int)
  _, codes = np.unique(np.stack(columns, axis=1), axis=0, return_inverse=True)
  return codes.ravel()


def blocked_permutations(values, donors, sample_strata, n_permutations, rng):
  """Shuffles of `values` that keep the samples of a donor together and keep the strata.

  The unit that is shuffled is a block: the samples of one donor with the same value. If
  `values` is constant within every donor, a block is a whole donor; a donor whose value
  changes, such as a patient sampled at two severities, has one block per value. Blocks only
  exchange values with blocks whose samples lie in the same strata. Returns the shuffles and
  the unit that was shuffled: "donor" if every block is a whole donor, "donor_value" otherwise.
  """
  values = np.asarray(values)
  _, donor_code = np.unique(donors, return_inverse=True)
  value_str = values.astype(str)
  _, block = np.unique(np.stack([donor_code.astype(str), value_str], axis=1), axis=0, return_inverse=True)
  block = block.ravel()
  # the value of each block, from its first sample
  _, first = np.unique(block, return_index=True)
  block_values = values[first]
  # the strata of each block: all strata its samples lie in
  frame = pd.DataFrame({"block": block, "stratum": sample_strata})
  block_key = frame.groupby("block")["stratum"].agg(lambda s: tuple(sorted(set(s)))).sort_index().to_numpy()
  groups = [np.flatnonzero([k == key for k in block_key]) for key in set(block_key)]
  shuffles = []
  for _ in range(n_permutations):
    shuffled = block_values.copy()
    for group in groups:
      shuffled[group] = block_values[rng.permutation(group)]
    shuffles.append(shuffled[block])
  unit = "donor" if len(block_values) == len(np.unique(donor_code)) else "donor_value"
  return shuffles, unit


def partition(X, values, numeric, conditioning, conditioning_numeric, donors, n_permutations, rng, distance="euclidean"):
  """How much of the variance of the representations `X` one covariate explains, alone and
  beyond the conditioning covariates, with a null distribution of the latter from shuffles
  that keep donors together and the conditioning covariates fixed.

  Returns a dict with:
    r2: R² of the covariate alone (marginal)
    r2_conditioning: R² of the conditioning covariates together
    r2_unique: variance explained by the covariate beyond the conditioning covariates, as a
      share of the total variance
    r2_shared: variance that the covariate and the conditioning covariates both explain
    r2_partial: variance explained by the covariate beyond the conditioning covariates, as a
      share of the variance they leave unexplained
    null_mean, p_value: of r2_partial under the shuffles
    score: r2_partial rescaled so that 0 is the mean of the shuffles and 1 is all the variance
      that the conditioning covariates leave
    permuted: the unit that was shuffled, "donor" or "donor_value" (see blocked_permutations)
  """
  F = factor(X, distance)
  total = float(np.sum(F**2))
  if total == 0:
    # all samples have the same representation
    return None
  Q_c = basis(np.hstack([design(v, n) for v, n in zip(conditioning, conditioning_numeric)])) if conditioning else np.zeros((len(F), 0))
  F_r = residualize(F, Q_c)
  remaining = float(np.sum(F_r**2))
  # if the conditioning covariates explain all the variance, nothing is left for the covariate
  nothing_left = remaining <= 1e-12 * total

  def partial(v):
    if nothing_left:
      return 0.0
    return explained(F_r, basis(residualize(design(v, numeric), Q_c))) / remaining

  r2 = explained(F, basis(design(values, numeric))) / total
  r2_conditioning = explained(F, Q_c) / total
  r2_partial = partial(values)
  r2_unique = r2_partial * (1 - r2_conditioning)
  shuffles, unit = blocked_permutations(values, donors, strata(conditioning, conditioning_numeric, len(F)), n_permutations, rng)
  null = np.array([partial(v) for v in shuffles])
  null_mean = float(null.mean())
  return {
    "n_samples": int(len(F)),
    "r2": r2,
    "r2_conditioning": r2_conditioning,
    "r2_unique": r2_unique,
    # R²(covariate) + R²(conditioning) − R²(both together)
    "r2_shared": r2 - r2_unique,
    "r2_partial": r2_partial,
    "null_mean": null_mean,
    "p_value": float((1 + (null >= r2_partial - 1e-12).sum()) / (1 + len(null))),
    "score": (r2_partial - null_mean) / (1 - null_mean) if null_mean < 1 else 0.0,
    "permuted": unit,
  }
