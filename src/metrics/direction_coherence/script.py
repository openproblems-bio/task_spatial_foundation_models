import sys

import numpy as np

## VIASH START
par = {
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "input_aggregated": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/aggregated.anndata.zarr",
  "output": "output.json",
  "n_permutations": 1000,
  "seed": 0,
}
meta = {
  "name": "direction_coherence",
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
import evaluation as ev

print(">> Read input", flush=True)
solution, aggregated = ev.read_inputs(par)
pairs = ev.pairs(solution)
if len(pairs) == 0:
  ev.not_applicable("the solution has no pair of a reference and a target sample")
X = np.asarray(aggregated[solution.obs_names].obsm["X_emb"], dtype=np.float64)
labels = solution.obs["label"].astype(str).to_numpy()
y = labels[pairs["target"]]
print(f"{len(pairs)} pairs, labels {dict(zip(*np.unique(y, return_counts=True)))}", flush=True)

print(">> The change from the reference to the target sample of each donor", flush=True)
log = ev.PreprocessingLog()
paired = np.r_[pairs["reference"], pairs["target"]]
preprocessor = ev.Preprocessor(**ev.representation_spec(aggregated)).fit(X[paired])
log.add(preprocessor)
delta = preprocessor.transform(X[pairs["target"]]) - preprocessor.transform(X[pairs["reference"]])
off_diagonal = ~np.eye(len(y), dtype=bool)


def cosines(vectors):
  norm = np.linalg.norm(vectors, axis=1, keepdims=True)
  unit = np.divide(vectors, norm, out=np.zeros_like(vectors), where=norm > 0)
  return unit @ unit.T


def coherence(labels, centered=False):
  """The mean cosine similarity of the changes of two donors with the same label minus that of
  two donors with different labels. Centered: of the changes minus the average of the mean
  change of each label (not the mean of all changes, which the more common label would
  dominate), so that a change shared by every label does not count."""
  same = (labels[:, None] == labels[None, :]) & off_diagonal
  different = labels[:, None] != labels[None, :]
  if not same.any() or not different.any():
    return None
  vectors = delta
  if centered:
    vectors = delta - np.mean([delta[labels == c].mean(axis=0) for c in np.unique(labels)], axis=0)
  similarity = cosines(vectors)
  return float(similarity[same].mean() - similarity[different].mean())


rng = np.random.default_rng(par["seed"])
permutations = [rng.permutation(y) for _ in range(par["n_permutations"])]
results = {}
for name, centered in (("raw", False), ("centered", True)):
  observed = coherence(y, centered)
  null = np.array([v for v in (coherence(p, centered) for p in permutations) if v is not None], dtype=float)
  scored = observed is not None and len(null) > 0
  results[name] = {
    "value": observed,
    "null_mean": float(null.mean()) if len(null) else None,
    "z_score": float((observed - null.mean()) / null.std()) if scored and null.std() > 0 else None,
    "p_value": float((1 + (null >= observed).sum()) / (1 + len(null))) if scored else None,
  }
  print(f"{name}: {results[name]}", flush=True)
study = ev.studies(solution)
assay = solution.obs["assay"].astype(str).to_numpy() if "assay" in solution.obs else np.repeat("", solution.n_obs)
batch = solution.obs["batch"].astype(str).to_numpy() if "batch" in solution.obs else assay
shared = (study[pairs["reference"]] == study[pairs["target"]]) & (assay[pairs["reference"]] == assay[pairs["target"]]) & (batch[pairs["reference"]] == batch[pairs["target"]])

print(">> Write output", flush=True)
ev.write_score(
  par["output"], aggregated, meta["name"], {"all": results["raw"]["value"]},
  **{key: value for key, value in results["raw"].items() if key != "value"},
  centered=results["centered"],
  n_pairs=len(y), fraction_same_study_and_assay=float(shared.mean()), preprocessing=log.extras(),
)
