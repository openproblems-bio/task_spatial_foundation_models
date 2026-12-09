import sys

import anndata as ad
import numpy as np
import openproblems as op
import pandas as pd

## VIASH START
par = {
  "input": "resources_test/common/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
  "obs_sample": "batch",
  "obs_label": None,
  "random_label": True,
  "obs_technical": ["assay", "dataset_id"],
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
      **{column: pd.Categorical(values.to_numpy()) for column, values in technical.items()},
    },
    index=pd.Index(samples),
  ),
  uns={name: adata.uns[name] for name in solution_uns_names if name in adata.uns},
)
output_solution.uns["label_name"] = label_name
if technical:
  output_solution.uns["technical_covariates"] = list(technical)
print("solution:", output_solution, flush=True)

print(">> Write data", flush=True)
output_dataset.write_zarr(par["output_dataset"])
output_solution.write_zarr(par["output_solution"])
