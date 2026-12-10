import sys

import numpy as np

## VIASH START
par = {
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "input_aggregated": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/aggregated.anndata.zarr",
  "output": "output.json",
  "n_permutations": 200,
  "seed": 0,
}
meta = {
  "name": "permanova",
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
import evaluation as ev
import permanova as pm

print(">> Read input", flush=True)
solution, aggregated = ev.read_inputs(par)
obs = solution.obs
# the label, and the other outcomes that pass their threshold; survival has no variance to
# partition. ordinal levels are compared as groups, like categories
types = dict(zip(solution.uns.get("outcomes", []), solution.uns.get("outcome_types", [])))
outcomes = {"label": "nominal"}
outcomes.update({
  name: kind for name, kind in types.items()
  if kind != "survival" and ev.applicable(solution, f"outcome_{name}")
})
technical = list(solution.uns.get("technical_covariates", []))
print("outcomes:", outcomes, flush=True)
print("technical variables:", technical, flush=True)
donors = ev.donors(solution)

print(">> Preprocess the representations", flush=True)
X = np.asarray(aggregated[solution.obs_names].obsm["X_emb"], dtype=np.float64)
preprocessor = ev.Preprocessor(**ev.representation_spec(aggregated)).fit(X)
log = ev.PreprocessingLog()
log.add(preprocessor)
Z = preprocessor.transform(X)

print(f">> Partition the variance, with {par['n_permutations']} shuffles of each outcome", flush=True)
rng = np.random.default_rng(par["seed"])
per_outcome = {}
for outcome, kind in outcomes.items():
  numeric = kind == "continuous"
  # samples without a value of the outcome are left out, for this outcome only
  known = obs[outcome].notna().to_numpy()
  values = obs[outcome].to_numpy()[known]
  values = values.astype(np.float64) if numeric else ev.strings(values)
  if known.sum() < 3 or len(np.unique(values)) < 2:
    print(f"{outcome}: fewer than 3 samples with a value, or a single value, skipped", flush=True)
    continue
  # a missing technical value is a value of its own
  conditioning = [ev.strings(obs[c].astype(object).fillna("NA").to_numpy()[known]) for c in technical]
  result = pm.partition(
    Z[known], values, numeric, conditioning, [False] * len(technical),
    donors[known], par["n_permutations"], rng,
  )
  if result is None:
    print(f"{outcome}: all samples have the same representation, skipped", flush=True)
    continue
  per_outcome[outcome] = {"type": kind, **result}
  print(f"{outcome}: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in result.items()), flush=True)

print(">> Write output", flush=True)
# the score is the label's; the other outcomes are extra fields. a mean over outcomes would
# have no positive control: each outcome can only explain its own share of the variance
ev.write_score(
  par["output"], aggregated, meta["name"],
  {"all": per_outcome["label"]["score"] if "label" in per_outcome else None},
  per_outcome=per_outcome,
  outcomes_mean=ev.mean_or_none([r["score"] for o, r in per_outcome.items() if o != "label"]),
  technical=technical, preprocessing=log.extras(),
)
