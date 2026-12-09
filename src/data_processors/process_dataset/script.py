import sys
import warnings

import anndata as ad
import numpy as np
import openproblems as op
import pandas as pd
import sklearn.metrics
import sklearn.model_selection

## VIASH START
par = {
  "input": "resources_test/common/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
  "obs_sample": "batch",
  "obs_label": None,
  "random_label": True,
  "obs_technical": ["assay", "dataset_id"],
  "obs_donor": "donor_id",
  "obs_covariates": None,
  "obs_outcomes": None,
  "obs_sex": "sex",
  "survival_clinical": None,
  "obs_study": "dataset_id",
  "obs_replicate_group": "donor_id",
  "obs_replicate_region": None,
  "obs_pair_id": None,
  "obs_pair_role": None,
  "n_split_repeats": 8,
  "n_cv_repeats": 3,
  "ignore_applicability": False,
  "split_seed": 0,
  "seed": 123,
  "output_dataset": "dataset.anndata.zarr",
  "output_solution": "solution.anndata.zarr",
}
meta = {
  "resources_dir": "target/executable/data_processors/process_dataset",
  "config": "target/executable/data_processors/process_dataset/.config.vsh.yaml",
}
## VIASH END

# import helper functions
sys.path.append(meta["resources_dir"])
from subset_h5ad_by_format import subset_h5ad_by_format

config = op.project.read_viash_config(meta["config"])

# a placeholder label makes every score meaningless, so it is never used by default
if par["obs_label"] and par["random_label"]:
  raise ValueError("Pass either --obs_label or --random_label, not both")
if not par["obs_label"] and not par["random_label"]:
  raise ValueError(
    "No sample-level label: pass --obs_label with the .obs column that holds it, or "
    "--random_label to split the samples at random into two placeholder groups (only "
    "for testing the pipeline)"
  )

print(">> Load data", flush=True)
adata = ad.read_zarr(par["input"])
print("input:", adata, flush=True)

print(f">> Find the samples in .obs['{par['obs_sample']}']", flush=True)
sample_id = adata.obs[par["obs_sample"]].astype(str)
adata.obs["sample_id"] = pd.Categorical(sample_id)
samples = sorted(sample_id.unique())
print(f"{len(samples)} samples", flush=True)

if par["obs_label"]:
  print(f">> Take the label of each sample from .obs['{par['obs_label']}']", flush=True)
  pairs = pd.DataFrame({
    "sample_id": sample_id.to_numpy(),
    "label": adata.obs[par["obs_label"]].astype(str).to_numpy(),
  }).drop_duplicates()
  ambiguous = pairs.loc[pairs["sample_id"].duplicated(), "sample_id"].unique()
  if len(ambiguous) > 0:
    raise ValueError(
      f".obs['{par['obs_label']}'] is not a sample-level variable: it differs between "
      f"the cells of samples {sorted(ambiguous)}"
    )
  label = pairs.set_index("sample_id")["label"].reindex(samples)
  label_name = par["obs_label"]
else:
  print(
    ">> WARNING: --random_label is set, so the samples are split at random into two "
    "groups as a placeholder label. Scores against this label are meaningless.",
    flush=True,
  )
  rng = np.random.default_rng(par["seed"])
  shuffled = rng.permutation(samples)
  n_first = len(samples) // 2
  label = pd.Series(
    ["group_a" if i < n_first else "group_b" for i in range(len(samples))],
    index=shuffled,
  ).reindex(samples)
  label_name = "random_split"

counts = label.value_counts()
print("samples per label:", counts.to_dict(), flush=True)
if (counts < 2).any():
  print(
    "WARNING: some labels have fewer than two samples, so a held-out sample of such "
    "a label cannot be predicted from the other samples",
    flush=True,
  )

print(">> Find the technical variables that can be measured", flush=True)
technical = {}
for column in par["obs_technical"] or []:
  if column not in adata.obs:
    print(f"{column}: not in the dataset, skipped", flush=True)
    continue
  # the value of each sample, joined with "+" in the rare case that its cells differ
  values = (
    pd.DataFrame({"sample": sample_id.to_numpy(), "value": adata.obs[column].astype(str).to_numpy()})
    .groupby("sample")["value"]
    .agg(lambda v: "+".join(sorted(set(v))))
    .reindex(samples)
  )
  counts_per_value = values.value_counts()
  # the neighbours of a sample can only carry a value that other samples share
  measurable = (counts_per_value >= 2).sum() >= 2
  print(
    f"{column}: samples per value {counts_per_value.to_dict()}"
    + ("" if measurable else ", not measurable: fewer than two values have at least 2 samples"),
    flush=True,
  )
  if measurable:
    technical[column] = values

MISSING = {"", "nan", "na", "none", "unknown"}


def values_per_sample(column):
  """The value of each sample in .obs[column], missing if absent or if its cells differ."""
  values = (
    pd.DataFrame({"sample": sample_id.to_numpy(), "value": adata.obs[column].astype(str).to_numpy()})
    .groupby("sample")["value"]
    .agg(lambda v: v.iloc[0] if v.nunique() == 1 else "")
    .reindex(samples)
  )
  return values.where(~values.str.strip().str.lower().isin(MISSING))


print(">> Find the donor of each sample", flush=True)
if par["obs_donor"] in adata.obs:
  donor = values_per_sample(par["obs_donor"]).fillna(pd.Series(samples, index=samples))
else:
  print(f"WARNING: no column {par['obs_donor']}: each sample is its own donor", flush=True)
  donor = pd.Series(samples, index=samples)
donor_counts = donor.value_counts()
print(f"{len(samples)} samples from {len(donor_counts)} donors, {int((donor_counts > 1).sum())} with more than one sample", flush=True)

def donor_values(values, what):
  """The value of each sample, set to missing for the donors whose samples differ."""
  frame = pd.DataFrame({"donor": donor, "value": values})
  differs = frame.dropna().groupby("donor")["value"].nunique() > 1
  if differs.any():
    print(f"WARNING: {what} differs between the samples of {int(differs.sum())} donors, which are set to missing", flush=True)
  return values.where(~donor.isin(differs[differs].index))


def determines_label(values):
  """Whether a categorical variable is derived from the label, such as a finer version of
  it: every value of it with at least 2 samples has a single label."""
  labels_per_value = pd.DataFrame({"value": values, "label": label}).dropna().groupby("value")["label"].agg(["nunique", "size"])
  shared = labels_per_value[labels_per_value["size"] >= 2]
  return len(shared) >= 2 and (shared["nunique"] == 1).all()


EVENT_VALUES = {
  "1": 1, "true": 1, "yes": 1, "dead": 1, "deceased": 1, "death": 1, "died": 1, "event": 1,
  "0": 0, "false": 0, "no": 0, "alive": 0, "censored": 0, "living": 0,
}


def parse_outcome(declaration):
  """`name:type[:spec]`: binary, nominal, continuous, ordinal (spec: the levels, lowest
  first, separated by <) or survival (spec: the columns of the time and the event,
  separated by a comma)."""
  parts = declaration.split(":", 2)
  if len(parts) < 2 or parts[1] not in ("binary", "nominal", "ordinal", "continuous", "survival"):
    raise ValueError(f"--obs_outcomes: '{declaration}' is not name:type[:spec] with a known type")
  name, kind = parts[0], parts[1]
  spec = parts[2] if len(parts) == 3 else None
  if kind in ("ordinal", "survival") and not spec:
    raise ValueError(f"--obs_outcomes: '{declaration}' needs the {'levels' if kind == 'ordinal' else 'time and event columns'}")
  return name, kind, spec


def automatic_type(values):
  """The type of a covariate given with --obs_covariates: continuous if at least 90% of its
  values are numbers (the others are missing), nominal otherwise."""
  numbers = pd.to_numeric(values, errors="coerce")
  return "continuous" if numbers.notna().sum() >= 0.9 * values.notna().sum() > 0 else "nominal"


print(">> Find the outcomes of the samples", flush=True)
declarations = [parse_outcome(d) for d in par["obs_outcomes"] or []]
declared = {name for name, _, _ in declarations}
for column in par["obs_covariates"] or []:
  if column not in declared and column in adata.obs:
    declarations.append((column, automatic_type(values_per_sample(column)), None))
    declared.add(column)
if par["obs_sex"] and par["obs_sex"] in adata.obs and par["obs_sex"] not in declared:
  # any representation of expression should capture sex, so it is a positive control
  declarations.append((par["obs_sex"], "nominal", None))

outcomes, outcome_types, survival_columns = {}, {}, {}
for name, kind, spec in declarations:
  if name in (par["obs_label"], par["obs_sample"], par["obs_donor"], "label"):
    print(f"{name}: the label, sample or donor, skipped", flush=True)
    continue
  if kind == "survival":
    time_column, event_column = spec.split(",")
    if time_column not in adata.obs or event_column not in adata.obs:
      print(f"{name}: no column {time_column} or {event_column}, skipped", flush=True)
      continue
    time = pd.to_numeric(values_per_sample(time_column), errors="coerce")
    raw_event = values_per_sample(event_column)
    # an event as a number (any number above 0 is an event) or a word such as "dead"
    event = (pd.to_numeric(raw_event, errors="coerce") > 0).astype(float).where(pd.to_numeric(raw_event, errors="coerce").notna())
    event = event.fillna(raw_event.str.strip().str.lower().map(EVENT_VALUES))
    known = time.notna() & event.notna()
    time, event = donor_values(time.where(known), name), donor_values(event.where(known).astype(float), name)
    survival_columns[name] = (time, event)
    outcome_types[name] = kind
    n_donors = donor[time.notna()].nunique()
    n_events = donor[(event == 1)].nunique()
    print(f"{name}: survival, {n_donors} donors with a follow-up, {n_events} with an event", flush=True)
    continue
  if name not in adata.obs:
    print(f"{name}: not in the dataset, skipped", flush=True)
    continue
  values = values_per_sample(name)
  if kind == "continuous":
    numbers = pd.to_numeric(values, errors="coerce")
    outcomes[name] = numbers
    print(f"{name}: continuous, {int(numbers.notna().sum())} samples with a value, {int(values.notna().sum() - numbers.notna().sum())} other values missing", flush=True)
  elif kind == "ordinal":
    levels = spec.split("<")
    unknown = sorted(set(values.dropna()) - set(levels))
    if unknown:
      print(f"{name}: values {unknown} are not among the levels {levels}, so they are missing", flush=True)
    values = values.where(values.isin(levels))
    if determines_label(values):
      print(f"{name}: determines the label, so it is derived from it, skipped", flush=True)
      continue
    outcomes[name] = pd.Series(pd.Categorical(values, categories=levels, ordered=True), index=values.index)
    print(f"{name}: ordinal {levels}, samples per level {values.value_counts().reindex(levels).fillna(0).astype(int).to_dict()}", flush=True)
  else:
    if kind == "binary" and values.nunique() > 2:
      raise ValueError(f"{name} is declared binary but has {values.nunique()} values: {sorted(values.dropna().unique())}")
    if determines_label(values):
      print(f"{name}: determines the label, so it is derived from it, skipped", flush=True)
      continue
    outcomes[name] = values
    print(f"{name}: {kind}, samples per value {values.value_counts().to_dict()}", flush=True)
  if outcomes[name].nunique() < 2:
    print(f"{name}: fewer than 2 values, skipped", flush=True)
    del outcomes[name]
    continue
  outcome_types[name] = kind

clinical = {}
for column in par["survival_clinical"] or []:
  if column in outcomes:
    continue
  if column not in adata.obs:
    print(f"{column}: clinical variable for the survival baseline not in the dataset, skipped", flush=True)
    continue
  values = values_per_sample(column)
  clinical[column] = pd.to_numeric(values, errors="coerce") if automatic_type(values) == "continuous" else values


print(f">> Split the donors into two halves, stratified by label, {par['n_split_repeats']} times", flush=True)
label_codes = pd.Categorical(label.to_numpy()).codes
halves = np.zeros((len(samples), par["n_split_repeats"]), dtype=int)
with warnings.catch_warnings():
  # with few samples, a label can have fewer samples than there are halves
  warnings.filterwarnings("ignore", message="The least populated class in y")
  for repeat in range(par["n_split_repeats"]):
    cv = sklearn.model_selection.StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=par["split_seed"] + repeat)
    for half, (_, test) in enumerate(cv.split(np.zeros(len(samples)), label_codes, groups=donor.to_numpy())):
      halves[test, repeat] = half

print(f">> Find the study of each sample in .obs['{par['obs_study']}']", flush=True)
if par["obs_study"] and par["obs_study"] in adata.obs:
  study = values_per_sample(par["obs_study"]).fillna("unknown")
else:
  print(f"WARNING: no column {par['obs_study']}: all samples are of one study", flush=True)
  study = pd.Series("all", index=samples)
print(f"{study.nunique()} studies", flush=True)

print(f">> Find the replicate group of each sample in .obs['{par['obs_replicate_group']}']", flush=True)
if par["obs_replicate_group"] and par["obs_replicate_group"] in adata.obs:
  replicate_group = values_per_sample(par["obs_replicate_group"]).fillna(pd.Series(samples, index=samples))
else:
  print(f"no column {par['obs_replicate_group']}: the replicate group of a sample is its donor", flush=True)
  replicate_group = donor
pairs = pd.DataFrame({"group": replicate_group, "label": label}).value_counts()
print(f"{int((pairs > 1).sum())} groups with more than one sample of the same label", flush=True)
replicate_region = None
if par["obs_replicate_region"] and par["obs_replicate_region"] in adata.obs:
  # the region of the tumor a sample was taken from, such as its core or border
  replicate_region = values_per_sample(par["obs_replicate_region"])
  print(f"replicate regions: {replicate_region.value_counts(dropna=False).to_dict()}", flush=True)

pair_id = pair_role = None
if par["obs_pair_id"] and par["obs_pair_role"]:
  print(f">> Find the pairs of samples in .obs['{par['obs_pair_id']}'] and .obs['{par['obs_pair_role']}']", flush=True)
  pair_id, pair_role = values_per_sample(par["obs_pair_id"]), values_per_sample(par["obs_pair_role"])
  complete = pd.DataFrame({"pair": pair_id, "role": pair_role}).dropna().groupby("pair")["role"].agg(lambda r: sorted(r) == ["reference", "target"])
  print(f"{int(complete.sum())} pairs of a reference and a target sample, {int((~complete).sum())} incomplete", flush=True)
  if (pair_role.dropna().nunique() and not set(pair_role.dropna()) <= {"reference", "target"}):
    raise ValueError(f".obs['{par['obs_pair_role']}'] must be 'reference' or 'target'")

print(">> Group the samples for the cross-validation: by study, if there are enough", flush=True)
# a donor in several studies joins them into one group: the groups are the connected
# components of the graph of donors and studies
parent = {}


def root(node):
  while parent.setdefault(node, node) != node:
    parent[node] = parent[parent[node]]
    node = parent[node]
  return node


for d, s in zip(donor, study):
  parent[root(("donor", d))] = root(("study", s))
study_group = pd.Series([root(("study", s))[1] for s in study], index=samples)
merged = study_group.nunique() < study.nunique()
if merged:
  print(f"donors in several studies join {study.nunique()} studies into {study_group.nunique()} groups", flush=True)
n_labels = label.nunique()
groups_with_every_label = int((pd.DataFrame({"group": study_group, "label": label}).groupby("group")["label"].nunique() == n_labels).sum())
N_FOLDS = 5
if groups_with_every_label >= N_FOLDS:
  cv_grouping, cv_group = "study", study_group
else:
  print(f"only {groups_with_every_label} study groups have every label, fewer than {N_FOLDS}: the folds are grouped by donor instead", flush=True)
  cv_grouping, cv_group = "donor", donor
n_folds = min(N_FOLDS, cv_group.nunique())
if n_folds < 2:
  raise ValueError("fewer than 2 donors: no cross-validation is possible")
print(f">> {n_folds}-fold cross-validation grouped by {cv_grouping}, stratified by label, {par['n_cv_repeats']} times", flush=True)


def stratified_group_folds(codes, groups, n_folds, rng):
  """Folds that keep each group together and have similar proportions of each label: the
  greedy assignment of scikit-learn's StratifiedGroupKFold (each group to the fold where
  the labels are then most evenly spread, ties to the smallest fold), with the groups in a
  random order, largest first up to a random factor. With few groups, such as studies,
  StratifiedGroupKFold only shuffles groups with the same label counts, so its repeats
  are nearly the same."""
  group_ids, group_of = np.unique(groups, return_inverse=True)
  counts = np.zeros((len(group_ids), codes.max() + 1))
  np.add.at(counts, (group_of, codes), 1)
  order = np.argsort(-counts.sum(axis=1) * rng.uniform(0.5, 1.5, len(group_ids)), kind="stable")
  fold_counts = np.zeros((n_folds, counts.shape[1]))
  fold_of_group = np.zeros(len(group_ids), dtype=int)
  for g in order:
    costs = []
    for f in range(n_folds):
      trial = fold_counts.copy()
      trial[f] += counts[g]
      costs.append((np.mean(np.std(trial / counts.sum(axis=0), axis=0)), trial[f].sum()))
    best = min(range(n_folds), key=lambda f: costs[f])
    fold_counts[best] += counts[g]
    fold_of_group[g] = best
  return fold_of_group[group_of]


folds = np.zeros((len(samples), par["n_cv_repeats"]), dtype=int)
cv_folds_summary = {}
for repeat in range(par["n_cv_repeats"]):
  folds[:, repeat] = stratified_group_folds(label_codes, cv_group.to_numpy(), n_folds, np.random.default_rng(repeat))
  balance = pd.crosstab(folds[:, repeat], label.to_numpy())
  for fold, counts in balance.iterrows():
    cv_folds_summary[f"repeat_{repeat}_fold_{fold}"] = {"n_samples": int(counts.sum()), **{str(k): int(v) for k, v in counts.items()}}
    shares = ", ".join(f"{k} {v / counts.sum():.0%}" for k, v in counts.items())
    print(f"repeat {repeat}, fold {fold}: {counts.sum()} samples ({shares})", flush=True)
# how alike the repeats are: with few groups, such as studies, they can hardly differ
cv_repeat_ari = {
  f"{a}_{b}": float(sklearn.metrics.adjusted_rand_score(folds[:, a], folds[:, b]))
  for a in range(par["n_cv_repeats"]) for b in range(a + 1, par["n_cv_repeats"])
}
print(f"adjusted Rand index between the fold assignments of the repeats: {cv_repeat_ari}", flush=True)
if cv_repeat_ari and np.mean(list(cv_repeat_ari.values())) > 0.8:
  print("WARNING: the repeats of the cross-validation are nearly the same folds (adjusted Rand index above 0.8)", flush=True)

print(">> Check which metrics the dataset has enough donors for", flush=True)
donors_per_label = pd.DataFrame({"donor": donor, "label": label}).groupby("label")["donor"].nunique()
per_study = pd.DataFrame({"study": study, "label": label, "donor": donor}).groupby("study").agg(
  labels=("label", "nunique"), donors=("donor", "nunique")
)
training_donors = min(
  pd.DataFrame({"donor": donor, "label": label})[folds[:, repeat] != fold].groupby("label")["donor"].nunique().reindex(donors_per_label.index).fillna(0).min()
  for repeat in range(par["n_cv_repeats"])
  for fold in range(n_folds)
)
applicability = {
  # the label kNN of the halves: 20 donors of each label
  "label_halves": bool(donors_per_label.min() >= 20),
  # the label kNN within studies: 3 studies with every label and 4 donors
  "label_within_study": bool(((per_study["labels"] == n_labels) & (per_study["donors"] >= 4)).sum() >= 3),
  # the probes: 10 donors of each label in every training fold
  "label_probe": bool(training_donors >= 10),
}


def merge_rare_levels(values, minimum):
  """An ordinal outcome with each level of fewer than `minimum` donors merged into an adjacent
  level: the level with the fewest donors into its neighbour with fewer donors (the only one,
  at an end), until every level has enough or one is left. Merged levels are named by their
  levels joined with "/", e.g. "G1/G1-G2". Also the number of donors whose level was merged."""
  values = values.cat.remove_unused_categories()
  groups = [[level] for level in values.cat.categories]
  merged_donors = 0
  while len(groups) > 1:
    counts = [donor[values.isin(group).to_numpy()].nunique() for group in groups]
    i = int(np.argmin(counts))
    if counts[i] >= minimum:
      break
    j = 1 if i == 0 else i - 1 if i == len(groups) - 1 or counts[i - 1] <= counts[i + 1] else i + 1
    merged_donors += counts[i]
    first, last = sorted((i, j))
    groups[first:last + 1] = [groups[first] + groups[last]]
  names = ["/".join(group) for group in groups]
  mapping = {level: name for group, name in zip(groups, names) for level in group}
  merged = pd.Categorical(values.astype(object).map(mapping), categories=names, ordered=True)
  return pd.Series(merged, index=values.index), merged_donors


rare_values = {}
for name, values in outcomes.items():
  kind = outcome_types[name]
  known = values.notna()
  rare_values[name] = {"merged_donors": 0, "missing_donors": 0}
  if kind in ("binary", "nominal"):
    # values of fewer than 20 donors are missing
    donors_per_value = pd.DataFrame({"donor": donor[known], "value": values[known]}).groupby("value")["donor"].nunique()
    rare = donors_per_value[donors_per_value < 20].index
    if len(rare) and not par["ignore_applicability"]:
      rare_values[name]["missing_donors"] = int(donor[values.isin(rare)].nunique())
      print(f"{name}: values with fewer than 20 donors are missing: {list(rare)} ({rare_values[name]['missing_donors']} donors)", flush=True)
      outcomes[name] = values = values.where(~values.isin(rare))
    applicability[f"outcome_{name}"] = bool(values.nunique() >= 2)
  else:
    if kind == "ordinal" and not par["ignore_applicability"]:
      merged, rare_values[name]["merged_donors"] = merge_rare_levels(values, 20)
      if rare_values[name]["merged_donors"]:
        print(f"{name}: levels with fewer than 20 donors merged into adjacent ones: {list(merged.cat.categories)} ({rare_values[name]['merged_donors']} donors moved)", flush=True)
      outcomes[name] = values = merged
    applicability[f"outcome_{name}"] = bool(donor[known].nunique() >= 20 and values[known].nunique() >= 2)
for name, (time, event) in survival_columns.items():
  applicability[f"outcome_{name}"] = bool(donor[time.notna()].nunique() >= 20 and donor[event == 1].nunique() >= 50)
for key, value in applicability.items():
  print(f"{key}: {'applicable' if value else 'not applicable'}", flush=True)
if par["ignore_applicability"]:
  print("WARNING: --ignore_applicability is set, so every metric is run", flush=True)
  applicability = {key: True for key in applicability}

print(">> Create the dataset", flush=True)
output_dataset = subset_h5ad_by_format(adata, config, "output_dataset")

print(">> Create the solution", flush=True)
solution_spec = next(
  arg for arg in config["all_arguments"] if arg["clean_name"] == "output_solution"
)
solution_uns_names = [field["name"] for field in solution_spec["info"]["format"]["uns"]]
output_solution = ad.AnnData(
  obs=pd.DataFrame(
    {
      "label": pd.Categorical(label.to_numpy()),
      "donor_id": pd.Categorical(donor.to_numpy()),
      "study": pd.Categorical(study.to_numpy()),
      "cv_group": pd.Categorical(cv_group.to_numpy()),
      "replicate_group": pd.Categorical(replicate_group.to_numpy()),
      **({"replicate_region": pd.Categorical(replicate_region.to_numpy())} if replicate_region is not None else {}),
      **({"pair_id": pd.Categorical(pair_id.to_numpy()), "pair_role": pd.Categorical(pair_role.to_numpy())} if pair_id is not None else {}),
      **{column: pd.Categorical(values.to_numpy()) for column, values in technical.items()},
      **{
        column: values.to_numpy(dtype=np.float64)
        if pd.api.types.is_numeric_dtype(values)
        else values.array if isinstance(values.dtype, pd.CategoricalDtype) else pd.Categorical(values.to_numpy())
        for column, values in {**outcomes, **clinical}.items()
      },
      **{
        f"{name}_{part}": values.to_numpy(dtype=np.float64)
        for name, columns in survival_columns.items()
        for part, values in zip(("time", "event"), columns)
      },
      **{f"half_{repeat}": halves[:, repeat] for repeat in range(par["n_split_repeats"])},
      **{f"cv_{repeat}": folds[:, repeat] for repeat in range(par["n_cv_repeats"])},
    },
    index=pd.Index(samples),
  ),
  uns={name: adata.uns[name] for name in solution_uns_names if name in adata.uns},
)
output_solution.uns["label_name"] = label_name
output_solution.uns["split_repeats"] = par["n_split_repeats"]
if technical:
  output_solution.uns["technical_covariates"] = list(technical)
output_solution.uns["cv_repeats"] = par["n_cv_repeats"]
output_solution.uns["cv_folds"] = n_folds
output_solution.uns["cv_grouping"] = cv_grouping
output_solution.uns["applicability"] = applicability
output_solution.uns["cv_folds_summary"] = cv_folds_summary
output_solution.uns["cv_repeat_ari"] = cv_repeat_ari
if rare_values:
  output_solution.uns["outcome_rare_values"] = rare_values
if pair_id is not None:
  output_solution.uns["paired"] = True
if outcome_types:
  output_solution.uns["outcomes"] = list(outcome_types)
  output_solution.uns["outcome_types"] = list(outcome_types.values())
if clinical or (par["survival_clinical"] and survival_columns):
  output_solution.uns["survival_clinical"] = [c for c in par["survival_clinical"] if c in outcomes or c in clinical]
print("solution:", output_solution, flush=True)

print(">> Write data", flush=True)
output_dataset.write_zarr(par["output_dataset"])
output_solution.write_zarr(par["output_solution"])
