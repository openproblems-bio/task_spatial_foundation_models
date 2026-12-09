# /// script
# requires-python = ">=3.12"
# dependencies = ["anndata==0.13.2", "h5py", "numpy", "pandas<3", "scipy", "scanpy", "statsmodels", "zarr", "lamindb==2.12.2"]
# ///
"""Common datasets from the CELLxGENE Census source h5ads, for a sample-level task.

One loader, one entry per dataset in `DATASETS`, as in `scripts/create_resources/cellxgene_census.py`
of the datasets repository (https://github.com/openproblems-bio/datasets).

Every Census release has two parts: `soma/`, all datasets in one matrix with only the standardised
columns, and `h5ads/`, the original file (source h5ad) of each dataset with all of its columns.
This script reads the source h5ads of the Census LTS release that the datasets repository also
uses (`--census_version`, 2025-11-08), the same files that `cellxgene_census.download_source_h5ad`
fetches. Why not the `soma/` part: it only has the standardised columns. A sample-level task needs
author columns that it drops, such as the sample id and the severity, and the standardised `disease`
can be wrong for the purpose (COMBAT codes sepsis as COVID-19; in Stephenson et al. `normal`
includes LPS-stimulated samples). A dataset that no Census release has (the CRC atlas was
published after the last one) is read from its versioned CELLxGENE Discover download (`h5ad_url`).

For each dataset, this script:
  1. downloads its source h5ad from the Census release (or `h5ad_url`) once (to `--cache_dir`);
  2. selects cells with the dataset's `obs_filter`, then optionally a number of random samples per
     label (`--samples_per_label`) and of random cells per sample (`--n_cells_per_sample`);
  3. removes cells with few genes and genes in few cells, as the Census loader of the datasets
     repository does;
  4. reads the raw counts of the selected cells only (`counts`, usually `raw/X`: CELLxGENE source
     h5ads keep normalised values in `X`), normalises them and writes both layers to the output
     store, one block of `--block_size` rows at a time, so that the whole matrix is never in
     memory (all of COMBAT has 1.1 billion non-zero counts);
  5. computes what `process_scrnaseq` of the datasets repository adds to a common dataset, with the
     same settings: `layers["normalized"]` (log CP10k), `var["hvg"]` and `var["hvg_score"]` (1000
     genes, cell_ranger flavour of scanpy, from per-gene means and variances summed over the
     blocks), `obsm["X_pca"]` on those genes (seed 0) and a kNN graph on it (15 neighbours,
     `obsp["knn_*"]`);
  6. writes `<output_dir>/<name>/dataset.anndata.zarr` (`<name>` is the part of the id after the
     last `/`, e.g. `combat`): the CELLxGENE obs columns, the dataset's
     `keep_obs` author columns, the layers and embeddings above and the `dataset_*` metadata in
     `uns`. Three columns have the same name in every dataset:
       * `sample_id`: the dataset's `obs_sample`
       * `label`: the dataset's `obs_label` (renamed with `obs_label_map`), the default sample-level label
       * `batch`: the dataset's `obs_batch` columns, joined with `+`
     so that the task's `process_dataset` runs on all of them with
     `--obs_sample sample_id --obs_label label`;
  7. with `--lamin_key_prefix`, saves that store as an artifact in LaminDB under
     `<prefix>/<name>/dataset.anndata.zarr` (`<name>` is the part of the id after the last `/`)
     and prints its `lamin://` uri for `info.test_resources` in `_viash.yaml`. The run of this
     script is tracked, so LaminDB records which code and arguments made the artifact. Saving the
     same content again returns the existing artifact; new content becomes a new version.

Usage (from the root of the repository; `uv` installs the dependencies listed above, and saving to
LaminDB needs `lamin login` with write access to the instance):

    # all cells of every dataset
    uv run scripts/create_resources/cellxgene_source_h5ad.py

    # all cells of COMBAT, saved to LaminDB
    uv run scripts/create_resources/cellxgene_source_h5ad.py --ids combat \\
      --lamin_key_prefix hackathon/task_spatial_foundation_models/resources

    # test resources: 2 samples per label, 100 cells each, saved to LaminDB
    uv run scripts/create_resources/cellxgene_source_h5ad.py --ids combat \\
      --samples_per_label 2 --n_cells_per_sample 100 --output_dir resources_test/common \\
      --lamin_key_prefix hackathon/task_spatial_foundation_models/resources_test
"""

import argparse
import shutil
import urllib.request
import warnings
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import zarr

def crc_replicates(obs: pd.DataFrame) -> pd.DataFrame:
  """The replicate structure of the samples of the CRC atlas, from its metadata, for
  `replicate_rank_halves`:

  * `replicate_group`: the donor and the time point, so that serial biopsies are not pooled
    with samples of the same time. The time point is the treatment status before resection
    (naive or treated, e.g. before and after treatment in Li 2023), and for the serial
    biopsies of Chen 2024 the time point in the sample id (`_T_I` to `_T_IV`).
  * `replicate_region`: the region of the tumor (`core` or `border`, from `tumor_source`;
    `unspecified` if unknown). A sample marked as tumor whose CELLxGENE disease is normal
    (`possibly_normal`) may be normal tissue; the filter of the dataset leaves these out, which
    is asserted here.

  The type of a pair of samples of the same donor and label then follows from these and from
  the dataset and assay of the two samples (see `replicate_rank_halves`): `serial`
  (different time points), `cross_study_or_assay`, `core_vs_border`, `same_region` or
  `other`.
  """
  sample = obs["sample_id"].astype(str)
  treatment = obs["treatment_status_before_resection"].astype(str).replace({"nan": "unknown"})
  serial = sample.str.extract(r"_T\d?_(I{1,3}|IV)$")[0]
  time_point = treatment.where(serial.isna(), treatment + "_" + serial.fillna(""))
  region = obs["tumor_source"].astype(str).where(obs["tumor_source"].astype(str).isin(["core", "border"]), "unspecified")
  region = region.where(obs["disease"].astype(str) != "normal", "possibly_normal")
  # the filter of the dataset leaves out the samples that may be normal tissue
  assert not (region == "possibly_normal").any(), "samples marked as tumour may be normal tissue: check the obs_filter"
  return pd.DataFrame(
    {"replicate_group": obs["donor_id"].astype(str) + "|" + time_point, "replicate_region": region},
    index=obs.index,
  )


DATASETS = [
  {
    "id": "cellxgene_census/combat",
    "cellxgene_dataset_id": "ebc2e1ff-c8f9-466a-acf4-9d291afaf8b3",
    "counts": "raw/X",
    "obs_sample": "scRNASeq_sample_ID",
    "obs_label": "Source",
    "obs_batch": ["Institute"],
    "obs_filter": "GEX_region != 'E: Doublets'",
    "keep_obs": [
      "scRNASeq_sample_ID", "Source", "Institute", "Outcome", "Death28", "Age", "TimeSinceOnset",
      "Hospitalstay", "SARSCoV2PCR", "major_subset", "minor_subset",
    ],
    "dataset_name": "COMBAT blood atlas",
    "dataset_url": "https://cellxgene.cziscience.com/collections/8f126edf-5405-4731-8374-b5ce11f53e82",
    "dataset_reference": "10.1016/j.cell.2022.01.012",
    "dataset_summary": "PBMCs of COVID-19, sepsis and flu patients and healthy volunteers, with the severity of COVID-19.",
    "dataset_description": (
      "COMBAT Consortium, 'A blood atlas of COVID-19 defines hallmarks of disease severity and specificity', "
      "Cell 2022: PBMCs of 124 donors in 140 samples (CELLxGENE dataset ebc2e1ff-c8f9-466a-acf4-9d291afaf8b3). "
      "The label is the `Source` column of the authors (COVID_MILD, COVID_SEV, COVID_CRIT, COVID_HCW_MILD, "
      "COVID_LDN, Sepsis, Flu, HV); the standardised `disease` codes sepsis as COVID-19. COVID_LDN are "
      "low-density neutrophil preparations. Flu and COVID_LDN samples come from St_Georges, all others from "
      "Oxford, so the batch is confounded with the label. The cells the authors marked as doublets are removed."
    ),
  },
  {
    "id": "cellxgene_census/stephenson_covid",
    "cellxgene_dataset_id": "c7775e88-49bf-4ba2-a03b-93f00447c958",
    "counts": "raw/X",
    "obs_sample": "sample_id",
    "obs_label": "Status_on_day_collection_summary",
    "obs_batch": ["Site"],
    "obs_filter": "Status_on_day_collection_summary not in ['LPS_90mins', 'LPS_10hours']",
    "keep_obs": [
      "Status_on_day_collection_summary", "Site", "Collection_Day", "Days_from_onset",
      "Worst_Clinical_Status", "Outcome", "Status", "Swab_result", "author_cell_type",
    ],
    "dataset_name": "Stephenson COVID-19 PBMC",
    "dataset_url": "https://cellxgene.cziscience.com/collections/ddfad306-714d-4cc0-9985-d9072820c530",
    "dataset_reference": "10.1038/s41591-021-01329-2",
    "dataset_summary": "PBMCs of COVID-19 patients of every severity and of healthy donors, some sampled over time.",
    "dataset_description": (
      "Stephenson et al., 'Single-cell multi-omics analysis of the immune response in COVID-19', Nature Medicine "
      "2021: PBMCs of 120 donors in 143 samples from three sites (CELLxGENE dataset "
      "c7775e88-49bf-4ba2-a03b-93f00447c958). The label is the severity on the day of collection "
      "(`Status_on_day_collection_summary`: Healthy, Asymptomatic, Mild, Moderate, Severe, Critical, Non_covid). "
      "The LPS-stimulated samples of healthy donors are removed; in the standardised `disease` they are `normal`."
    ),
  },
  {
    "id": "cellxgene/crc_atlas_msi",
    "cellxgene_dataset_id": "05a8c945-bc12-414f-960d-a31943bbcdd1",
    # published after the last Census release (2025-11-10): the versioned CELLxGENE Discover download
    "h5ad_url": "https://datasets.cellxgene.cziscience.com/4a8b9568-965e-46b8-a427-baab6bf018e5.h5ad",
    "counts": "raw/X",
    "obs_sample": "sample_id",
    "obs_label": "microsatellite_status",
    "obs_label_map": {"MSI-H": "MSI"},
    "obs_batch": ["dataset"],
    # raw counts only (some studies shared only normalised values), primary tumours, no sorting for
    # cell types (it changes the composition), and a known microsatellite status. A sample the atlas
    # marks as tumour but CELLxGENE as normal (the `_N_` samples of Joanito 2022 SG2 and a
    # para-cancer sample of Zheng 2022) may be normal tissue, so it is left out
    "obs_filter": (
      "matrix_type == 'raw counts' and sample_type == 'tumor' and disease != 'normal' "
      "and enrichment_cell_types == 'naive' and microsatellite_status in ['MSI', 'MSI-H', 'MSS']"
    ),
    "keep_obs": [
      "study_id", "dataset", "platform", "tumor_source", "anatomic_location", "anatomic_region",
      "histological_type", "microsatellite_status", "mismatch_repair_deficiency_status", "CMS_type",
      "tumor_stage", "tumor_stage_TNM", "tumor_stage_TNM_T", "tumor_stage_TNM_N", "tumor_stage_TNM_M",
      "tumor_grade", "KRAS_status", "BRAF_status", "TP53_status", "APC_status", "PIK3CA_status",
      "SMAD4_status", "treatment_status_before_resection", "treatment_drug", "treatment_response",
      "RECIST", "immune_infiltration_type", "age", "cell_type_coarse_crc_atlas",
      "cell_type_middle_crc_atlas", "cell_type_fine_crc_atlas",
    ],
    # the replicate structure of the samples, for replicate_rank_halves
    "derive_obs": crc_replicates,
    "dataset_name": "Colorectal cancer atlas (MSI vs MSS)",
    "dataset_url": "https://cellxgene.cziscience.com/collections/3a844375-60ea-474b-adf1-98e76928baee",
    "dataset_reference": "10.1016/j.ccell.2025.12.003",
    "dataset_summary": "Primary colorectal tumours of the single-cell CRC atlas, labelled by microsatellite status.",
    "dataset_description": (
      "The core single-cell colorectal cancer atlas ('Single-cell integration and multi-modal profiling reveals "
      "phenotypes and spatial organization of neutrophils in colorectal cancer', Cancer Cell 2025; CELLxGENE "
      "dataset 05a8c945-bc12-414f-960d-a31943bbcdd1), which integrates 45 studies. Kept: primary tumour samples "
      "with raw counts, not sorted for cell types, with a known microsatellite status. The label is "
      "`microsatellite_status` with MSI-H merged into MSI (MSI vs MSS). The other clinical columns (CMS type, "
      "stage, grade, mutations, treatment) are kept. The batch is the atlas' `dataset` (study and protocol); "
      "MSI samples come from fewer studies than MSS samples. Samples the atlas marks as tumour but CELLxGENE as "
      "normal (`disease`) are left out, as they may be normal tissue. `replicate_group` (donor and time point) "
      "and `replicate_region` (core, border or unspecified) describe the samples of the same donor."
    ),
  },
]

# CELLxGENE columns of the raw dataset format (datasets repository, src/api/file_raw.yaml)
CXG_OBS = [
  "assay", "assay_ontology_term_id",
  "cell_type", "cell_type_ontology_term_id",
  "development_stage", "development_stage_ontology_term_id",
  "disease", "disease_ontology_term_id",
  "donor_id", "is_primary_data",
  "self_reported_ethnicity", "self_reported_ethnicity_ontology_term_id",
  "sex", "sex_ontology_term_id",
  "suspension_type",
  "tissue", "tissue_ontology_term_id", "tissue_type",
]
ORGANISM_OBS = ["organism", "organism_ontology_term_id"]

# the public bucket of the Census, over https so that no AWS client is needed
CENSUS_H5AD_URL = (
  "https://cellxgene-census-public-us-west-2.s3.us-west-2.amazonaws.com/cell-census/{version}/h5ads/{dataset_id}.h5ad"
)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--ids", nargs="*", help="Datasets to build, by id or by the part after the last '/'; default all.")
parser.add_argument("--output_dir", default="resources/datasets")
parser.add_argument("--census_version", default="2025-11-08", help="A Census release, as a date: an LTS release stays available.")
parser.add_argument("--cache_dir", default="~/.cache/openproblems/cellxgene", help="Where source h5ads are downloaded to.")
parser.add_argument("--n_cells_per_sample", type=int, default=0, help="Random cells per sample; 0 keeps all.")
parser.add_argument("--samples_per_label", type=int, default=0, help="Random samples per label; 0 keeps all.")
parser.add_argument("--cell_filter_min_genes", type=int, default=50)
parser.add_argument("--gene_filter_min_cells", type=int, default=5)
parser.add_argument("--block_size", type=int, default=50_000, help="Rows of the count matrix read at once.")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--overwrite", action="store_true")
parser.add_argument("--lamin_key_prefix", help="Save each dataset to LaminDB under this key prefix; default: do not save.")
parser.add_argument("--lamin_instance", default="openproblems-bio/openproblems-staging")
args = parser.parse_args()


def fetch(dataset: dict) -> Path:
  """Download the source h5ad of a dataset once and return its local path.

  From the Census release, or from `h5ad_url` for a dataset that no Census release has (the
  versioned download link of CELLxGENE Discover, which stays the same for a dataset version).
  """
  if dataset.get("h5ad_url"):
    url = dataset["h5ad_url"]
    path = Path(args.cache_dir).expanduser() / "discover" / url.rsplit("/", 1)[-1]
  else:
    dataset_id = dataset["cellxgene_dataset_id"]
    url = CENSUS_H5AD_URL.format(version=args.census_version, dataset_id=dataset_id)
    path = Path(args.cache_dir).expanduser() / args.census_version / f"{dataset_id}.h5ad"
  if not path.exists():
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    print(f">> Downloading {url} to {path}", flush=True)
    with urllib.request.urlopen(url) as response, open(part, "wb") as out:
      shutil.copyfileobj(response, out, length=16 * 2**20)
    part.rename(path)
  return path


def sample_labels(obs: pd.DataFrame, dataset: dict) -> pd.Series:
  """The label of each cell: the dataset's `obs_label`, renamed with its `obs_label_map` if any."""
  return obs[dataset["obs_label"]].astype(str).replace(dataset.get("obs_label_map", {}))


def select_cells(obs: pd.DataFrame, dataset: dict, rng: np.random.Generator) -> np.ndarray:
  """Sorted row indices of the cells to keep."""
  keep = np.ones(len(obs), dtype=bool)
  if dataset.get("obs_filter"):
    keep &= obs.eval(dataset["obs_filter"]).to_numpy(dtype=bool)
  print(f"   {keep.sum()} of {len(obs)} cells pass `{dataset.get('obs_filter')}`", flush=True)

  sample = obs[dataset["obs_sample"]].astype(str).to_numpy()
  label = sample_labels(obs, dataset).to_numpy()
  samples = pd.DataFrame({"sample": sample[keep], "label": label[keep]}).drop_duplicates()
  assert not samples["sample"].duplicated().any(), f"{dataset['obs_label']} is not constant within a sample"
  if args.samples_per_label:
    picked = [
      rng.choice(group.to_numpy(), size=min(len(group), args.samples_per_label), replace=False)
      for _, group in samples.groupby("label")["sample"]
    ]
    keep &= np.isin(sample, np.concatenate(picked))

  rows = np.flatnonzero(keep)
  if args.n_cells_per_sample:
    rows = np.concatenate([
      rng.choice(idx.to_numpy(), size=min(len(idx), args.n_cells_per_sample), replace=False)
      for _, idx in pd.Series(rows).groupby(sample[rows])
    ])
  return np.sort(rows)


def row_blocks(group: h5py.Group, rows: np.ndarray, indptr: np.ndarray, with_counts: bool = True):
  """Yield the given (sorted) rows of a CSR matrix in an h5ad, a block of `--block_size` rows at a time.

  With `with_counts`, the values are checked to be integers and returned as int32; without, only the
  positions of the non-zero values are read (all values are 1).
  """
  assert group.attrs["encoding-type"] == "csr_matrix", f"expected a CSR matrix, got {group.attrs['encoding-type']}"
  n_vars = int(group.attrs["shape"][1])
  block_ids = rows // args.block_size
  for block_id in np.unique(block_ids):
    sel = rows[block_ids == block_id]
    lo, hi = sel[0], sel[-1] + 1  # only read the span of the selected rows
    start, end = indptr[lo], indptr[hi]
    if with_counts:
      values = group["data"][start:end]
      assert np.all(values == np.round(values)), "the counts are not integers: is `counts` the right matrix?"
      values = values.astype(np.int32)
    else:
      values = np.ones(end - start, dtype=np.int8)
    block = sp.csr_matrix((values, group["indices"][start:end], indptr[lo:hi + 1] - start), shape=(hi - lo, n_vars))
    yield block[sel - lo]


def as_object_strings(df: pd.DataFrame) -> pd.DataFrame:
  """Store names and text as plain Python strings (dtype object).

  pandas >= 3 keeps text as its "string" dtype, which older anndata refuses to write; with plain
  strings, components with any anndata version can read and rewrite the dataset.
  """
  df = df.copy()
  df.index = pd.Index(df.index.astype(str).to_numpy(dtype=object), dtype=object)
  for col in list(df.columns):
    if isinstance(df[col].dtype, pd.CategoricalDtype):
      values = df[col].astype(str).to_numpy(dtype=object)
      categories = pd.Index(sorted(set(values)), dtype=object)
      df[col] = pd.Categorical(values, categories=categories)
    elif pd.api.types.is_string_dtype(df[col].dtype):
      df[col] = pd.Series(df[col].astype(str).to_numpy(dtype=object), index=df.index, dtype=object)
  return df


def cell_ranger_hvg(mean: np.ndarray, var: np.ndarray, n_top_genes: int) -> tuple[np.ndarray, np.ndarray]:
  """`sc.pp.highly_variable_genes(flavor="cell_ranger", n_top_genes=...)` from per-gene means and variances.

  The same steps as scanpy (`_highly_variable_genes_single_batch` in scanpy 1.12), which needs the
  whole matrix in memory: dispersion = variance / mean, normalised within 20 bins of the mean by
  the median and the median absolute deviation; the genes with the highest normalised dispersion
  are highly variable. Returns the mask and the normalised dispersion (`dispersions_norm`).
  """
  from statsmodels.robust import mad

  mean = mean.copy()
  mean[mean == 0] = 1e-12
  df = pd.DataFrame({"means": mean, "dispersions": var / mean})
  bins = pd.cut(df["means"], bins=np.r_[-np.inf, np.percentile(mean, np.arange(10, 105, 5)), np.inf])
  df["mean_bin"] = bins.cat.set_categories(bins.cat.categories.astype("string"), rename=True)
  with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=RuntimeWarning)  # "Mean of empty slice", as in scanpy
    stats = df.groupby("mean_bin", observed=True)["dispersions"].agg(avg="median", dev=mad)
  stats = stats.loc[df["mean_bin"]].set_index(df.index)
  dispersions_norm = ((df["dispersions"] - stats["avg"]) / stats["dev"]).to_numpy()

  scores = dispersions_norm[~np.isnan(dispersions_norm)]
  cutoff = np.sort(scores)[::-1][min(n_top_genes, scores.size) - 1]
  hvg = np.nan_to_num(dispersions_norm, nan=-np.inf, posinf=np.inf) >= cutoff
  return hvg, dispersions_norm


def build(dataset: dict, rng: np.random.Generator, output: Path) -> tuple[pd.DataFrame, int]:
  """Write the dataset to `output`, a block of rows at a time; return its obs and number of genes."""
  path = fetch(dataset)
  counts_key = dataset.get("counts", "raw/X")
  var_key = "raw/var" if counts_key == "raw/X" else "var"

  with h5py.File(path, "r") as h5:
    print(">> Reading metadata", flush=True)
    obs_all = ad.io.read_elem(h5["obs"])
    var = ad.io.read_elem(h5[var_key])
    # CELLxGENE schema >= 6 keeps the organism in uns instead of obs
    organism = {k: ad.io.read_elem(h5["uns"][k]) for k in ORGANISM_OBS if k in h5["uns"]}
    group = h5[counts_key]
    indptr = group["indptr"][:]

    print(">> Selecting cells", flush=True)
    rows = select_cells(obs_all, dataset, rng)
    print(f"   {len(rows)} cells selected", flush=True)

    print(">> Filtering cells and genes", flush=True)
    keep_cells = np.diff(indptr)[rows] >= args.cell_filter_min_genes
    rows = rows[keep_cells]
    n_cells_per_gene = np.zeros(int(group.attrs["shape"][1]), dtype=np.int64)
    for block in row_blocks(group, rows, indptr, with_counts=False):
      n_cells_per_gene += np.bincount(block.indices, minlength=block.shape[1])
    keep_genes = n_cells_per_gene >= args.gene_filter_min_cells
    var = var.loc[keep_genes]
    print(f"   removed {(~keep_cells).sum()} cells and {(~keep_genes).sum()} genes", flush=True)

    obs_sel = obs_all.iloc[rows]
    obs = obs_sel[CXG_OBS + [c for c in dataset["keep_obs"] if c not in CXG_OBS]].copy()
    for key in ORGANISM_OBS:
      obs[key] = obs_sel[key] if key in obs_sel else organism[key]
    obs["sample_id"] = obs_sel[dataset["obs_sample"]].astype(str)
    obs["label"] = sample_labels(obs_sel, dataset)
    obs["batch"] = obs_sel[dataset["obs_batch"]].astype(str).agg("+".join, axis=1)
    if dataset.get("derive_obs"):
      derived = dataset["derive_obs"](obs_sel.assign(sample_id=obs["sample_id"]))
      for column in derived.columns:
        obs[column] = derived[column]
    for col in obs.columns:
      if obs[col].dtype == object:
        obs[col] = obs[col].astype("category")
      if isinstance(obs[col].dtype, pd.CategoricalDtype):
        obs[col] = obs[col].cat.remove_unused_categories()
    obs = as_object_strings(obs)
    del obs_all, obs_sel

    var_out = pd.DataFrame(
      {"feature_id": var.index.astype(str), "feature_name": var["feature_name"].astype(str).to_numpy()},
      index=var.index.astype(str),
    )
    var_out.index.name = None
    var_out = as_object_strings(var_out)

    subset = []
    if args.samples_per_label:
      subset.append(f"{args.samples_per_label} random samples per label")
    if args.n_cells_per_sample:
      subset.append(f"{args.n_cells_per_sample} random cells per sample")
    if dataset.get("h5ad_url"):
      source = f"the CELLxGENE Discover download {dataset['h5ad_url']}"
    else:
      source = f"the source h5ad of CELLxGENE Census {args.census_version}"
    description = dataset["dataset_description"] + f" Read from {source}."
    if subset:
      description += f" Subset to {' and '.join(subset)} (seed {args.seed})."
    uns = {
      "dataset_id": dataset["id"],
      "dataset_name": dataset["dataset_name"],
      "dataset_url": dataset["dataset_url"],
      "dataset_reference": dataset["dataset_reference"],
      "dataset_summary": dataset["dataset_summary"],
      "dataset_description": description,
      "dataset_organism": str(obs["organism"].iloc[0]).lower().replace(" ", "_"),
      "normalization_id": "log_cp10k",
    }

    # the store without layers first, then the layers a block of rows at a time
    output.parent.mkdir(parents=True, exist_ok=True)
    ad.AnnData(obs=obs, var=var_out, uns=uns).write_zarr(output)
    store = zarr.open_group(output, mode="r+", use_consolidated=False)
    layers = store.require_group("layers")

    print(f">> Reading counts from {counts_key}, normalising (log CP10k) and writing the layers", flush=True)
    gene_sum = np.zeros(len(var_out))
    gene_sum_sq = np.zeros(len(var_out))
    n_written = 0
    for block in row_blocks(group, rows, indptr):
      counts = block[:, keep_genes]
      library = np.asarray(counts.sum(axis=1)).ravel()
      normalized = (sp.diags((1e4 / library).astype(np.float32)) @ counts.astype(np.float32)).tocsr()
      normalized.data = np.log1p(normalized.data)
      gene_sum += np.bincount(normalized.indices, weights=normalized.data, minlength=len(var_out))
      gene_sum_sq += np.bincount(
        normalized.indices, weights=np.square(normalized.data, dtype=np.float64), minlength=len(var_out)
      )
      for key, matrix in [("counts", counts), ("normalized", normalized)]:
        if n_written == 0:
          ad.io.write_elem(layers, key, matrix)
        else:
          ad.io.sparse_dataset(layers[key]).append(matrix)
      n_written += counts.shape[0]
      print(f"   wrote {n_written} of {len(rows)} cells", flush=True)
  assert n_written == len(obs)

  # the hvg, pca and knn processors of the datasets repository, with the settings of process_scrnaseq
  print(">> Highly variable genes", flush=True)
  n = len(obs)
  mean = gene_sum / n
  variance = (gene_sum_sq / n - mean**2) * (n / (n - 1))  # unbiased, as scanpy
  hvg, hvg_score = cell_ranger_hvg(mean, variance, n_top_genes=1000)
  var_out["hvg"] = hvg
  var_out["hvg_score"] = hvg_score

  print(">> PCA", flush=True)
  normalized = ad.io.sparse_dataset(layers["normalized"])
  normalized_hvg = sp.vstack(
    [normalized[start:start + args.block_size][:, hvg] for start in range(0, n, args.block_size)], format="csr"
  )
  X_pca, loadings, variance_ratio, pca_variance = sc.tl.pca(normalized_hvg, random_state=0, return_info=True)
  del normalized_hvg
  full_loadings = np.zeros((len(var_out), loadings.shape[0]), dtype=loadings.dtype)
  full_loadings[hvg] = loadings.T
  uns["pca_variance"] = {"variance": pca_variance, "variance_ratio": variance_ratio}

  print(">> kNN graph", flush=True)
  graph = ad.AnnData(obs=pd.DataFrame(index=obs.index), obsm={"X_pca": X_pca})
  sc.pp.neighbors(graph, use_rep="X_pca", key_added="knn", n_neighbors=15, random_state=0)
  uns["knn"] = graph.uns["knn"]

  ad.io.write_elem(store, "var", var_out)
  ad.io.write_elem(store, "obsm", {"X_pca": X_pca})
  ad.io.write_elem(store, "varm", {"pca_loadings": full_loadings})
  ad.io.write_elem(store, "obsp", dict(graph.obsp))
  ad.io.write_elem(store, "uns", uns)
  zarr.consolidate_metadata(output)
  return obs, len(var_out)


def summarise(obs: pd.DataFrame, n_vars: int, output: Path):
  samples = obs.groupby("sample_id", observed=True).agg(
    label=("label", "first"), donor=("donor_id", "first"), batch=("batch", "first"), n_cells=("batch", "size")
  )
  print(f"\nWrote {len(obs)} cells x {n_vars} genes from {len(samples)} samples of "
        f"{samples['donor'].nunique()} donors to {output}")
  print("\nSamples per label and batch:")
  print(pd.crosstab(samples["label"], samples["batch"], margins=True).to_string())
  print(f"\nCells per sample: min {samples['n_cells'].min()}, median {samples['n_cells'].median():.0f}, "
        f"max {samples['n_cells'].max()}\n")


selected = DATASETS
if args.ids:
  selected = [d for d in DATASETS if d["id"] in args.ids or d["id"].rsplit("/", 1)[-1] in args.ids]
  found = {d["id"] for d in selected} | {d["id"].rsplit("/", 1)[-1] for d in selected}
  unknown = set(args.ids) - found
  assert not unknown, f"Unknown ids {sorted(unknown)}; known: {[d['id'] for d in DATASETS]}"

if args.lamin_key_prefix:
  import lamindb as ln

  ln.connect(args.lamin_instance)
  # the instance is shared by all tasks, so the task is part of the key (as in common/helper_functions/lamin_helpers.py)
  ln.track(key="task_spatial_foundation_models/scripts/create_resources/cellxgene_source_h5ad.py")

for dataset in selected:
  print(f"\n===== {dataset['id']}", flush=True)
  output = Path(args.output_dir) / dataset["id"].rsplit("/", 1)[-1] / "dataset.anndata.zarr"
  if output.exists() and not args.overwrite:
    print(f"{output} exists, not rebuilding it; pass --overwrite to rebuild it")
  else:
    if output.exists():
      shutil.rmtree(output)
    obs, n_vars = build(dataset, np.random.default_rng(args.seed), output)
    summarise(obs, n_vars, output)

  if args.lamin_key_prefix:
    key = f"{args.lamin_key_prefix.rstrip('/')}/{dataset['id'].rsplit('/', 1)[-1]}/dataset.anndata.zarr"
    uns = ad.io.read_elem(zarr.open_group(output, mode="r")["uns"])
    artifact = ln.Artifact(
      output, key=key, description=f"{uns['dataset_name']}: {uns['dataset_description']}", overwrite_versions=False
    ).save()
    print(f"Saved {key}: lamin://{args.lamin_instance}/artifact/{artifact.uid}")

if args.lamin_key_prefix:
  ln.finish()
