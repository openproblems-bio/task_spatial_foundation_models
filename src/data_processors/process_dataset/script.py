import sys
import warnings

import anndata as ad
import numpy as np
import openproblems as op
import pandas as pd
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
  "n_split_repeats": 8,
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

print(">> Find the covariates of the samples", flush=True)
covariates = {}
for column in par["obs_covariates"] or []:
  if column not in adata.obs or column in (par["obs_label"], par["obs_sample"], par["obs_donor"], "label"):
    print(f"{column}: not in the dataset, or the label, sample or donor, skipped", flush=True)
    continue
  values = values_per_sample(column)
  numbers = pd.to_numeric(values, errors="coerce")
  # a column of numbers with a few other values, such as age ranges, is continuous, and
  # those values are missing
  if numbers.notna().sum() >= 0.9 * values.notna().sum() > 0:
    covariates[column] = numbers
    print(
      f"{column}: continuous, {int(numbers.notna().sum())} samples with a value, "
      f"{int(values.notna().sum() - numbers.notna().sum())} other values missing",
      flush=True,
    )
    continue
  # a covariate that determines the label, such as a finer version of it, is derived
  # from the label: every value of it with at least 2 samples has a single label
  labels_per_value = pd.DataFrame({"value": values, "label": label}).dropna().groupby("value")["label"].agg(["nunique", "size"])
  shared = labels_per_value[labels_per_value["size"] >= 2]
  if len(shared) >= 2 and (shared["nunique"] == 1).all():
    print(f"{column}: determines the label, so it is derived from it, skipped", flush=True)
    continue
  covariates[column] = values
  print(f"{column}: categorical, samples per value {values.value_counts().to_dict()}", flush=True)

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
      **{column: pd.Categorical(values.to_numpy()) for column, values in technical.items()},
      **{
        column: values.to_numpy(dtype=np.float64) if pd.api.types.is_numeric_dtype(values) else pd.Categorical(values.to_numpy())
        for column, values in covariates.items()
      },
      **{f"half_{repeat}": halves[:, repeat] for repeat in range(par["n_split_repeats"])},
    },
    index=pd.Index(samples),
  ),
  uns={name: adata.uns[name] for name in solution_uns_names if name in adata.uns},
)
output_solution.uns["label_name"] = label_name
output_solution.uns["split_repeats"] = par["n_split_repeats"]
if technical:
  output_solution.uns["technical_covariates"] = list(technical)
if covariates:
  output_solution.uns["covariates"] = list(covariates)
print("solution:", output_solution, flush=True)

print(">> Write data", flush=True)
output_dataset.write_zarr(par["output_dataset"])
output_solution.write_zarr(par["output_solution"])
