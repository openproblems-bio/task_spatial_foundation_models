"""Checks of the shared steps of the metrics in `evaluation.py`, on simulated samples: the
preprocessing learns nothing from the rows it is not fitted on, and the chance-corrected
scores are 0 for a representation without information and 1 for the label itself."""

import sys

import numpy as np

## VIASH START
meta = {
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
import evaluation as ev  # noqa: E402

rng = np.random.default_rng(0)
n = 120
label = np.repeat(["a", "b", "c"], [60, 40, 20])
# a few donors with two samples
donors = np.array([f"d{i // 2}" if i < 20 else f"d{i}" for i in range(n)])
study = np.array([f"s{i % 4}" for i in range(n)])
one_hot = (label[:, None] == np.unique(label)[None, :]).astype(float)
zeros = np.zeros((n, 5))
noise = rng.normal(size=(n, 30))
blocks = [(0, 20), (20, 30)]

print(">> The preprocessing fitted on training rows does not depend on the other rows", flush=True)
train, test = np.arange(80), np.arange(80, n)
fitted = ev.Preprocessor(blocks=blocks).fit(noise[train])
shifted = noise.copy()
shifted[test] += 100
refitted = ev.Preprocessor(blocks=blocks).fit(shifted[train])
assert np.allclose(fitted.transform(noise[train]), refitted.transform(shifted[train]))
assert np.allclose(fitted.mean_, refitted.mean_) and np.allclose(fitted.scale_, refitted.scale_)
assert fitted.n_components_ == min(50, 30, len(train) - 1)

print(">> A block of features weighs as one feature", flush=True)
p = ev.Preprocessor(blocks=blocks, max_components=100).fit(noise)
Z = p._scale(noise)
assert np.isclose(Z[:, :20].var(axis=0).sum(), 1) and np.isclose(Z[:, 20:].var(axis=0).sum(), 1)

print(">> Coordinates are only centered", flush=True)
p = ev.Preprocessor(kind="coordinates", max_components=100).fit(noise * 3)
assert np.allclose(p._scale(noise * 3), noise * 3 - (noise * 3).mean(axis=0))

print(">> Without features that vary, every sample gets 0 and nothing fails", flush=True)
p = ev.Preprocessor().fit(zeros)
assert p.n_components_ == 0 and np.all(p.transform(zeros) == 0)
model = ev.fit_classifier(zeros, label, donors, {"kind": "features", "blocks": None})
probabilities = ev.classifier_probabilities(model, zeros, label, np.unique(label))
assert np.isclose(ev.classification_scores(label, probabilities, np.unique(label))["balanced_accuracy"], 1 / 3)

print(">> mAP@R: 0 without information, 1 for the label", flush=True)
for name, X, expected in [("no_information", zeros, 0), ("true_label_embedding", one_hot, 1)]:
  distances = ev.preprocessed_distances(X, {"kind": "features", "blocks": None})
  for strata in (None, study):
    score, extras = ev.map_score(distances, donors, label, strata=strata, null_strata=strata, n_permutations=50)
    print(f"{name}, within study: {strata is not None}: {score:.4f} {extras}", flush=True)
    assert abs(score - expected) <= 0.01, (name, score)

print(">> Batch excess: 0 for the label, as the null shuffles the batch within the label", flush=True)
batch = np.where(rng.random(n) < 0.5, "x", "y")
distances = ev.preprocessed_distances(one_hot, {"kind": "features", "blocks": None})
_, extras = ev.map_score(distances, donors, batch, null_strata=label, n_permutations=50)
assert abs(extras["raw"] - extras["null_mean"]) <= 0.02, extras

# with donors of two samples, which are excluded together, the observed score is one draw
# of the null, so it is 0 up to the noise of the null
print(">> Neighbour means: 0 without information, up to the noise of the null", flush=True)
age = rng.normal(50, 10, n)
grade = rng.integers(0, 4, n).astype(float)
distances = ev.preprocessed_distances(zeros, {"kind": "features", "blocks": None})
for values, kind in [(age, "continuous"), (grade, "ordinal")]:
  score, extras = ev.neighbour_mean_score(distances, donors, values, kind, strata=label, null_strata=label, n_permutations=50)
  print(f"{kind}: {score:.4f} {extras}", flush=True)
  assert abs(score) <= max(0.01, 3 * extras["null_sd"]), (kind, score)

print(">> Neighbour means: high when the representation is the value", flush=True)
distances = ev.preprocessed_distances(np.c_[age, grade], {"kind": "features", "blocks": None})
score, _ = ev.neighbour_mean_score(distances, donors, age, "continuous", n_permutations=50)
assert score > 0.8, score

print(">> Ties: the expected value over all orders is the mean over random tie-breaks", flush=True)
# representations on a coarse grid, so that many distances tie
grid = rng.integers(0, 3, size=(n, 2)).astype(float)
distances = np.sqrt(((grid[:, None] - grid[None, :]) ** 2).sum(axis=-1))
codes = ev.categorical_codes(label)
keep = codes >= 0
candidates, candidate_distances = ev.ranked_candidates(distances, donors, keep=keep)
expected, _ = ev.map_at_r(candidates, ev.Ties(candidate_distances), codes, keep)
draws, means = [], []
ages = rng.normal(50, 10, n)
for _ in range(2000):
  # a random order of the tied candidates: jitter far below the gap between distances
  jittered = distances + rng.uniform(0, 1e-6, distances.shape)
  c, d = ev.ranked_candidates(jittered, donors, keep=keep)
  draws.append(ev.map_at_r(c, ev.Ties(d), codes, keep)[0])
  means.append(ages[c[:, :5]].mean(axis=1))
print(f"expected {expected:.5f}, mean of random tie-breaks {np.mean(draws):.5f} (SD {np.std(draws):.5f})", flush=True)
assert abs(expected - np.mean(draws)) < 4 * np.std(draws) / np.sqrt(len(draws)) + 1e-9
weights = ev.neighbour_weights(candidate_distances, 5)
shared = (weights * ages[np.maximum(candidates, 0)]).sum(axis=1) / 5
assert np.allclose(shared, np.mean(means, axis=0), atol=4 * np.std(means, axis=0).max() / np.sqrt(len(means)) + 1e-9)

print(">> The ordinal C-index", flush=True)
assert ev.ordinal_c_index([0, 1, 2], [0.1, 0.5, 0.9]) == 1
assert ev.ordinal_c_index([0, 1, 2], [0.9, 0.5, 0.1]) == 0
assert ev.ordinal_c_index([0, 1, 2], [1, 1, 1]) == 0.5

print("All checks passed", flush=True)
