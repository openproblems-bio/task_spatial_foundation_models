# /// script
# requires-python = ">=3.12"
# dependencies = ["anndata==0.13.2", "h5py", "numpy", "pandas<3", "scipy", "scanpy", "lamindb==2.12.2"]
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
includes LPS-stimulated samples).

For each dataset, this script:
  1. downloads its source h5ad from the Census release once (to `--cache_dir`);
  2. selects cells with the dataset's `obs_filter`, then optionally a number of random samples per
     label (`--samples_per_label`) and of random cells per sample (`--n_cells_per_sample`);
  3. reads the raw counts of the selected cells only, in blocks of rows (`counts`, usually `raw/X`:
     CELLxGENE source h5ads keep normalised values in `X`);
  4. removes cells with few genes and genes in few cells, as the Census loader of the datasets
     repository does;
  5. computes what `process_scrnaseq` of the datasets repository adds to a common dataset, with the
     same settings: `layers["normalized"]` (log CP10k), `var["hvg"]` and `var["hvg_score"]` (1000
     genes, cell_ranger flavour), `obsm["X_pca"]` on those genes (seed 0) and a kNN graph on it
     (15 neighbours, `obsp["knn_*"]`);
  6. writes `<output_dir>/<name>/dataset.anndata.zarr` (`<name>` is the part of the id after the
     last `/`, e.g. `combat`): the CELLxGENE obs columns, the dataset's
     `keep_obs` author columns, the layers and embeddings above and the `dataset_*` metadata in
     `uns`. Three columns have the same name in every dataset:
       * `sample_id`: the dataset's `obs_sample`
       * `label`: the dataset's `obs_label`, the default sample-level label
       * `batch`: the dataset's `obs_batch` columns, joined with `+`
     so that the task's `process_dataset` runs on all of them with
     `--obs_sample sample_id --obs_label label`;
  7. with `--lamin_key_prefix`, saves that store as an artifact in LaminDB under
     `<prefix>/<name>/dataset.anndata.zarr` (`<name>` is the part of the id after the last `/`)
     and prints its `lamin://` uri for `info.test_resources` in `_viash.yaml`. The run of this
     script is tracked, so LaminDB records which code and arguments made the artifact. Saving the
     same content again returns the existing artifact; new content becomes a new version.

All cells of a dataset can need more memory than a laptop has (COMBAT: 1.1 billion non-zero
counts); there, subsample with `--n_cells_per_sample`.

Usage (from the root of the repository; `uv` installs the dependencies listed above, and saving to
LaminDB needs `lamin login` with write access to the instance):

    # every dataset, 1000 cells per sample
    uv run scripts/create_resources/cellxgene_source_h5ad.py --n_cells_per_sample 1000

    # test resources: 2 samples per label, 100 cells each, saved to LaminDB
    uv run scripts/create_resources/cellxgene_source_h5ad.py --ids combat \\
      --samples_per_label 2 --n_cells_per_sample 100 --output_dir resources_test/common \\
      --lamin_key_prefix hackathon/task_spatial_foundation_models/resources_test
"""

import argparse
import shutil
import urllib.request
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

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


def fetch(dataset_id: str) -> Path:
  """Download the source h5ad of a dataset from the Census release once and return its local path."""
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


def select_cells(obs: pd.DataFrame, dataset: dict, rng: np.random.Generator) -> np.ndarray:
  """Sorted row indices of the cells to keep."""
  keep = np.ones(len(obs), dtype=bool)
  if dataset.get("obs_filter"):
    keep &= obs.eval(dataset["obs_filter"]).to_numpy(dtype=bool)
  print(f"   {keep.sum()} of {len(obs)} cells pass `{dataset.get('obs_filter')}`", flush=True)

  sample = obs[dataset["obs_sample"]].astype(str).to_numpy()
  label = obs[dataset["obs_label"]].astype(str).to_numpy()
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


def read_rows(group: h5py.Group, rows: np.ndarray) -> sp.csr_matrix:
  """Read the given (sorted) rows of a CSR matrix in an h5ad as integer counts, a block at a time."""
  assert group.attrs["encoding-type"] == "csr_matrix", f"expected a CSR matrix, got {group.attrs['encoding-type']}"
  n_vars = int(group.attrs["shape"][1])
  indptr = group["indptr"][:]
  blocks = []
  for block_id in np.unique(rows // args.block_size):
    sel = rows[(rows // args.block_size) == block_id]
    lo, hi = sel[0], sel[-1] + 1  # only read the span of the selected rows
    start, end = indptr[lo], indptr[hi]
    data = group["data"][start:end]
    assert np.all(data == np.round(data)), "the counts are not integers: is `counts` the right matrix?"
    block = sp.csr_matrix(
      (data.astype(np.int32), group["indices"][start:end], indptr[lo:hi + 1] - start),
      shape=(hi - lo, n_vars),
    )
    blocks.append(block[sel - lo])
    print(f"   read rows up to {hi} of {len(indptr) - 1}", flush=True)
  return sp.vstack(blocks, format="csr")


def build(dataset: dict, rng: np.random.Generator) -> ad.AnnData:
  path = fetch(dataset["cellxgene_dataset_id"])
  counts_key = dataset.get("counts", "raw/X")
  var_key = "raw/var" if counts_key == "raw/X" else "var"

  print(">> Reading metadata", flush=True)
  with h5py.File(path, "r") as h5:
    obs_all = ad.io.read_elem(h5["obs"])
    var = ad.io.read_elem(h5[var_key])
    # CELLxGENE schema >= 6 keeps the organism in uns instead of obs
    organism = {k: ad.io.read_elem(h5["uns"][k]) for k in ORGANISM_OBS if k in h5["uns"]}

    print(">> Selecting cells", flush=True)
    rows = select_cells(obs_all, dataset, rng)
    print(f"   {len(rows)} cells selected", flush=True)

    print(f">> Reading counts from {counts_key}", flush=True)
    counts = read_rows(h5[counts_key], rows)

  obs_sel = obs_all.iloc[rows]
  obs = obs_sel[CXG_OBS + [c for c in dataset["keep_obs"] if c not in CXG_OBS]].copy()
  for key in ORGANISM_OBS:
    obs[key] = obs_sel[key] if key in obs_sel else organism[key]
  obs["sample_id"] = obs_sel[dataset["obs_sample"]].astype(str)
  obs["label"] = obs_sel[dataset["obs_label"]].astype(str)
  obs["batch"] = obs_sel[dataset["obs_batch"]].astype(str).agg("+".join, axis=1)
  for col in obs.columns:
    if obs[col].dtype == object:
      obs[col] = obs[col].astype("category")
    if isinstance(obs[col].dtype, pd.CategoricalDtype):
      obs[col] = obs[col].cat.remove_unused_categories()

  print(">> Filtering cells and genes", flush=True)
  keep_cells = np.diff(counts.indptr) >= args.cell_filter_min_genes
  counts, obs = counts[keep_cells], obs[keep_cells]
  keep_genes = np.bincount(counts.indices, minlength=counts.shape[1]) >= args.gene_filter_min_cells
  counts, var = counts[:, keep_genes], var.loc[keep_genes]
  print(f"   removed {(~keep_cells).sum()} cells and {(~keep_genes).sum()} genes", flush=True)

  print(">> Normalising (log CP10k)", flush=True)
  library = np.asarray(counts.sum(axis=1)).ravel()
  normalized = (sp.diags((1e4 / library).astype(np.float32)) @ counts.astype(np.float32)).tocsr()
  normalized.data = np.log1p(normalized.data)

  var_out = pd.DataFrame(
    {"feature_id": var.index.astype(str), "feature_name": var["feature_name"].astype(str).to_numpy()},
    index=var.index.astype(str),
  )
  var_out.index.name = None

  subset = []
  if args.samples_per_label:
    subset.append(f"{args.samples_per_label} random samples per label")
  if args.n_cells_per_sample:
    subset.append(f"{args.n_cells_per_sample} random cells per sample")
  description = dataset["dataset_description"] + f" Read from the source h5ad of CELLxGENE Census {args.census_version}."
  if subset:
    description += f" Subset to {' and '.join(subset)} (seed {args.seed})."

  adata = ad.AnnData(
    obs=obs,
    var=var_out,
    layers={"counts": counts, "normalized": normalized},
    uns={
      "dataset_id": dataset["id"],
      "dataset_name": dataset["dataset_name"],
      "dataset_url": dataset["dataset_url"],
      "dataset_reference": dataset["dataset_reference"],
      "dataset_summary": dataset["dataset_summary"],
      "dataset_description": description,
      "dataset_organism": str(obs["organism"].iloc[0]).lower().replace(" ", "_"),
      "normalization_id": "log_cp10k",
    },
  )

  # the hvg, pca and knn processors of the datasets repository, with the settings of process_scrnaseq
  print(">> Highly variable genes", flush=True)
  hvg = sc.pp.highly_variable_genes(
    adata, layer="normalized", n_top_genes=1000, flavor="cell_ranger", inplace=False
  )
  adata.var["hvg"] = hvg["highly_variable"].to_numpy()
  adata.var["hvg_score"] = hvg["dispersions_norm"].to_numpy()

  print(">> PCA", flush=True)
  is_hvg = adata.var["hvg"].to_numpy(dtype=bool)
  X_pca, loadings, variance_ratio, variance = sc.tl.pca(
    adata.layers["normalized"][:, is_hvg], random_state=0, return_info=True
  )
  adata.obsm["X_pca"] = X_pca
  full_loadings = np.zeros((adata.n_vars, loadings.shape[0]), dtype=loadings.dtype)
  full_loadings[is_hvg] = loadings.T
  adata.varm["pca_loadings"] = full_loadings
  adata.uns["pca_variance"] = {"variance": variance, "variance_ratio": variance_ratio}

  print(">> kNN graph", flush=True)
  sc.pp.neighbors(adata, use_rep="X_pca", key_added="knn", n_neighbors=15, random_state=0)

  # pandas >= 3 keeps text as its "string" dtype, which older anndata refuses to write: store names
  # and text as plain Python strings (dtype object), so components with any anndata version can
  # read and rewrite them
  for df in [adata.obs, adata.var]:
    df.index = pd.Index(df.index.astype(str).to_numpy(dtype=object), dtype=object)
    for col in list(df.columns):
      if isinstance(df[col].dtype, pd.CategoricalDtype):
        values = df[col].astype(str).to_numpy(dtype=object)
        categories = pd.Index(sorted(set(values)), dtype=object)
        df[col] = pd.Categorical(values, categories=categories)
      elif pd.api.types.is_string_dtype(df[col].dtype):
        df[col] = pd.Series(df[col].astype(str).to_numpy(dtype=object), index=df.index, dtype=object)
  return adata


def summarise(adata: ad.AnnData, output: Path):
  samples = adata.obs.groupby("sample_id", observed=True).agg(
    label=("label", "first"), donor=("donor_id", "first"), batch=("batch", "first"), n_cells=("batch", "size")
  )
  print(f"\nWrote {adata.n_obs} cells x {adata.n_vars} genes from {len(samples)} samples of "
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
    adata = build(dataset, np.random.default_rng(args.seed))
    output.parent.mkdir(parents=True, exist_ok=True)
    adata.write_zarr(output)
    summarise(adata, output)

  if args.lamin_key_prefix:
    key = f"{args.lamin_key_prefix.rstrip('/')}/{dataset['id'].rsplit('/', 1)[-1]}/dataset.anndata.zarr"
    uns = ad.read_zarr(output).uns
    artifact = ln.Artifact(
      output, key=key, description=f"{uns['dataset_name']}: {uns['dataset_description']}", overwrite_versions=False
    ).save()
    print(f"Saved {key}: lamin://{args.lamin_instance}/artifact/{artifact.uid}")

if args.lamin_key_prefix:
  ln.finish()
