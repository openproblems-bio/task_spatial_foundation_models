# /// script
# requires-python = ">=3.12"
# dependencies = ["anndata", "h5py", "fsspec", "aiohttp", "requests", "numpy", "pandas<3", "pyarrow", "scipy", "scanpy"]
# ///
"""A paired version of the CRC atlas: a primary tumor and a normal sample of the same donors.

For the directional metrics (`direction_coherence`, `direction_probe`), which compare the
change from the normal to the tumor sample of each donor between MSI and MSS tumors. The
donors are those of the CRC dataset (`cellxgene/crc_atlas_msi`, MSI vs MSS) that also have a
normal sample. For each donor, one tumor and one normal sample of the same dataset (study and
protocol) and assay, with raw counts and not sorted for cell types: the tumor before any
treatment if there is one, then the samples with the most cells. Tumor samples are those of the
CRC dataset: the atlas `sample_type` is tumor and the CELLxGENE `disease` is not normal (a
sample marked as tumor but normal in CELLxGENE may be normal tissue). Normal samples are those
whose `sample_type` is normal, whatever their `disease`: some studies record the donor's disease
there for every sample.

The CELLxGENE Discover file of the atlas is 31 GB, so it is not downloaded: `.obs` and the
counts of the selected cells (at most `--n_cells_per_sample` random cells per sample) are read
over HTTP range requests (backed access), which reads the chunks of the count matrix that
hold those cells only.

Each sample keeps the label of its donor's tumor (`label`, MSI or MSS), and gets
`pair_id` (the donor) and `pair_role` (`reference` for the normal sample, `target` for the
tumor). The rest is as in the common datasets: `layers["counts"]` and
`layers["normalized"]` (log CP10k), `var["hvg"]` and `var["hvg_score"]` (1000 genes,
cell_ranger flavour), `obsm["X_pca"]`, and `batch` (the atlas `dataset`).

Usage, from the root of the repository:

    uv run scripts/create_resources/crc_paired.py --obs_parquet <cached obs of the atlas>

writes `resources/datasets/crc_atlas_msi_paired/dataset.anndata.zarr`. It is not stored in
LaminDB.
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path

import anndata as ad
import fsspec
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

# the source: a CELLxGENE dataset, one of its versions, and the file of that version, which
# the script checks before it reads anything, so that a rebuild reads the same data
DATASET_ID = "05a8c945-bc12-414f-960d-a31943bbcdd1"
DATASET_VERSION_ID = "4a8b9568-965e-46b8-a427-baab6bf018e5"
URL = f"https://datasets.cellxgene.cziscience.com/{DATASET_VERSION_ID}.h5ad"
VERSIONS_API = f"https://api.cellxgene.cziscience.com/curation/v1/datasets/{DATASET_ID}/versions"
OBS = [
  "dataset", "sample_id", "sample_type", "donor_id", "matrix_type", "enrichment_cell_types", "assay",
  "assay_ontology_term_id", "microsatellite_status", "treatment_status_before_resection", "disease",
  "tumor_source", "study_id", "cell_type", "cell_type_ontology_term_id", "tissue", "tissue_type", "sex",
  "development_stage", "suspension_type", "is_primary_data", "CMS_type", "tumor_stage", "age",
]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--obs_parquet", help="The atlas .obs, if already read, as parquet with the rows in file order.")
parser.add_argument("--output", default="resources/datasets/crc_atlas_msi_paired/dataset.anndata.zarr")
parser.add_argument("--n_cells_per_sample", type=int, default=300)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
t0 = time.time()


def log(message):
  print(f"[{time.time() - t0:.0f}s] {message}", flush=True)


def open_remote():
  # a block cache, so that chunks next to each other in the file are fetched together
  return fsspec.open(URL, "rb", block_size=8 * 2**20, cache_type="blockcache")


def read_obs():
  """The columns of .obs that the selection needs: from `--obs_parquet` if it has them, the
  others over HTTP."""
  cached = pd.read_parquet(args.obs_parquet) if args.obs_parquet else pd.DataFrame()
  columns = {name: cached[name].to_numpy() for name in OBS if name in cached}
  missing = [name for name in OBS if name not in columns]
  if missing:
    with open_remote() as f:
      group = h5py.File(f, "r")["obs"]
      for name in missing:
        columns[name] = ad.io.read_elem(group[name])
        log(f"read .obs['{name}']")
  return pd.DataFrame(columns)


def source():
  """The CELLxGENE dataset, version and file this build reads, with the size and ETag of the
  file, after checking that the version belongs to the dataset and that the file is that of the
  version."""
  with urllib.request.urlopen(VERSIONS_API, timeout=60) as response:
    versions = json.load(response)
  version = next((v for v in versions if v["dataset_version_id"] == DATASET_VERSION_ID), None)
  assert version is not None, f"{DATASET_VERSION_ID} is not a version of the CELLxGENE dataset {DATASET_ID}"
  assert URL in [a["url"] for a in version.get("assets", [])], f"{URL} is not a file of version {DATASET_VERSION_ID}"
  with urllib.request.urlopen(urllib.request.Request(URL, method="HEAD"), timeout=60) as response:
    headers = response.headers
  return {
    "source_dataset_id": DATASET_ID,
    "source_dataset_version_id": DATASET_VERSION_ID,
    "source_published_at": version.get("published_at", ""),
    "source_url": URL,
    "source_size": int(headers["Content-Length"]),
    "source_etag": headers["ETag"].strip('"'),
  }


log(">> Check the source")
provenance = source()
log(json.dumps(provenance))

log(">> Read .obs of the atlas")
obs = read_obs()
obs["row"] = np.arange(len(obs))

log(">> Pick a tumor and a normal sample of each donor of the CRC dataset")
samples = obs.groupby("sample_id", observed=True).agg(
  dataset=("dataset", "first"), sample_type=("sample_type", "first"), donor=("donor_id", "first"),
  matrix=("matrix_type", "first"), enrichment=("enrichment_cell_types", "first"), assay=("assay", "first"),
  msi=("microsatellite_status", "first"), treatment=("treatment_status_before_resection", "first"),
  disease=("disease", "first"), n_cells=("row", "size"),
).reset_index()
samples = samples[(samples["matrix"] == "raw counts") & (samples["enrichment"] == "naive")]
samples["msi"] = samples["msi"].astype(str).replace({"MSI-H": "MSI"})
# tumours as in the CRC dataset (`scripts/create_resources/cellxgene_source_h5ad.py`): a sample
# the atlas marks as tumour but CELLxGENE as normal may be normal tissue, so it is left out.
# Normals by the atlas `sample_type` alone: some studies (Joanito 2022 SG1 and KUL5, Li 2023)
# record the donor's disease in CELLxGENE's `disease` for every sample, normal tissue included
tumors = samples[(samples["sample_type"] == "tumor") & (samples["disease"] != "normal") & samples["msi"].isin(["MSI", "MSS"])]
normals = samples[samples["sample_type"] == "normal"]
log(f"{int((normals['disease'] != 'normal').sum())} normal samples with the donor's disease in `disease`")
pairs = []
for donor, tumor in tumors.groupby("donor", observed=True):
  candidates = tumor.merge(normals[normals["donor"] == donor], on=["dataset", "assay"], suffixes=("_t", "_n"))
  if candidates.empty:
    continue
  candidates["naive"] = candidates["treatment_t"].astype(str).isin(["naive", "nan"])
  best = candidates.sort_values(["naive", "n_cells_t", "n_cells_n"], ascending=False).iloc[0]
  pairs.append({"donor": donor, "label": best["msi_t"], "tumor": best["sample_id_t"], "normal": best["sample_id_n"]})
pairs = pd.DataFrame(pairs)
counts = pairs["label"].value_counts()
log(f"{len(pairs)} donors with a tumor and a normal sample: {counts.to_dict()}")
if counts.min() < 20:
  raise SystemExit(f"fewer than 20 donors of a label have both samples: {counts.to_dict()}")

rng = np.random.default_rng(args.seed)
rows = []
for sample in pd.concat([pairs["tumor"], pairs["normal"]]):
  members = obs["row"].to_numpy()[obs["sample_id"].to_numpy() == sample]
  rows.append(rng.choice(members, min(args.n_cells_per_sample, len(members)), replace=False))
rows = np.sort(np.concatenate(rows))
log(f"{len(rows)} cells")

def read_counts(rows):
  """The counts of the given rows of `raw/X`, read over HTTP: runs of rows whose values are
  close in the file are read as one slice each, so that only the chunks that hold them are
  fetched. Also the genes (`raw/var`)."""
  with open_remote() as f:
    h = h5py.File(f, "r")
    group = h["raw/X"]
    n_genes = int(group.attrs["shape"][1])
    indptr = group["indptr"][:]
    log("read the row pointers")
    chunk = group["data"].chunks[0]
    starts, ends = indptr[rows], indptr[rows + 1]
    breaks = np.flatnonzero(starts[1:] - ends[:-1] > 2 * chunk) + 1
    data, indices = [], []
    for i, run in enumerate(np.split(np.arange(len(rows)), breaks)):
      s, e = starts[run[0]], ends[run[-1]]
      block_data, block_indices = group["data"][s:e], group["indices"][s:e]
      for r in run:
        data.append(block_data[starts[r] - s:ends[r] - s])
        indices.append(block_indices[starts[r] - s:ends[r] - s])
      if i % 500 == 0:
        log(f"run {i + 1} of {len(breaks) + 1}")
    var = ad.io.read_elem(h["raw/var"])
  matrix = sp.csr_matrix(
    (np.concatenate(data).astype(np.float32), np.concatenate(indices), np.r_[0, np.cumsum(ends - starts)]),
    shape=(len(rows), n_genes),
  )
  return matrix, var


# the counts read over HTTP are kept next to the output, so that a rerun does not read them again
cache = Path(args.output).parent / "counts_cache.h5ad"
if cache.exists() and np.array_equal(ad.read_h5ad(cache, backed="r").obs["row"].to_numpy(), rows):
  log(f">> Read the counts of those cells from {cache}")
  cached = ad.read_h5ad(cache)
  # a cache of another source, or of a file that changed since, is not used
  recorded = {key: cached.uns.get(key) for key in provenance}
  assert recorded == provenance, f"the cache was read from another source: {recorded}; delete {cache}"
  counts_matrix, var = cached.X, cached.var
else:
  log(">> Read the counts of those cells over HTTP")
  counts_matrix, var = read_counts(rows)
  cache.parent.mkdir(parents=True, exist_ok=True)
  ad.AnnData(X=counts_matrix, obs=pd.DataFrame({"row": rows}, index=[str(r) for r in rows]), var=var, uns=provenance).write_h5ad(cache)
assert np.allclose(counts_matrix.data, np.round(counts_matrix.data)), "raw/X does not hold integer counts"

log(">> Build the dataset")
cells = obs.iloc[rows].copy()
label_of = dict(zip(pairs["donor"], pairs["label"]))
role_of = {**{s: "target" for s in pairs["tumor"]}, **{s: "reference" for s in pairs["normal"]}}
cells["label"] = cells["donor_id"].astype(str).map(label_of)
cells["pair_id"] = cells["donor_id"].astype(str)
cells["pair_role"] = cells["sample_id"].astype(str).map(role_of)
cells["batch"] = cells["dataset"].astype(str)
cells.index = pd.Index([f"cell_{r}" for r in rows])
cells = cells.drop(columns=["row"])
for column in cells.columns:
  if cells[column].dtype == object or isinstance(cells[column].dtype, pd.CategoricalDtype):
    cells[column] = pd.Categorical(cells[column].astype(str))
genes = pd.DataFrame(
  {"feature_id": var.index.astype(str), "feature_name": (var["feature_name"] if "feature_name" in var else var.index).astype(str)},
  index=var.index.astype(str),
)
adata = ad.AnnData(X=counts_matrix, obs=cells, var=genes)
# genes in few cells and cells with few genes, as the common datasets
sc.pp.filter_cells(adata, min_genes=50)
sc.pp.filter_genes(adata, min_cells=5)
adata.layers["counts"] = sp.csr_matrix(adata.X).astype(np.int32)
normalized = sc.pp.normalize_total(adata, target_sum=1e4, layer="counts", inplace=False)["X"]
adata.layers["normalized"] = sp.csr_matrix(normalized).log1p()
adata.X = adata.layers["normalized"]
hvg = sc.pp.highly_variable_genes(adata, n_top_genes=1000, flavor="cell_ranger", inplace=False)
adata.var["hvg"] = hvg["highly_variable"].to_numpy()
adata.var["hvg_score"] = hvg["dispersions_norm"].fillna(0).to_numpy()
adata.obsm["X_pca"] = sc.pp.pca(adata[:, adata.var["hvg"]].X, n_comps=50, random_state=0)
adata.X = None
adata.uns = {
  "dataset_id": "cellxgene/crc_atlas_msi_paired",
  "dataset_name": "Colorectal cancer atlas, tumor and normal pairs (MSI vs MSS)",
  "dataset_url": "https://cellxgene.cziscience.com/collections/3a844375-60ea-474b-adf1-98e76928baee",
  "dataset_reference": "10.1016/j.ccell.2025.12.003",
  "dataset_summary": "A primary tumor and a normal sample of the same donors of the CRC atlas, labelled by the microsatellite status of the tumor.",
  "dataset_description": (
    f"The donors of the CRC dataset (MSI vs MSS) with a normal sample: {len(pairs)} donors "
    f"({counts.to_dict()}), one primary tumor and one normal sample each, of the same dataset and assay, raw "
    "counts, not sorted for cell types. `pair_id` is the donor and `pair_role` is `reference` for the normal "
    "and `target` for the tumor sample; both have the label of the tumor. At most "
    f"{args.n_cells_per_sample} random cells per sample (seed {args.seed}). Read over HTTP from the CELLxGENE "
    f"dataset {DATASET_ID}, version {DATASET_VERSION_ID} ({URL})."
  ),
  "dataset_organism": "homo_sapiens",
  "normalization_id": "log_cp10k",
  **provenance,
}
log(str(adata))
Path(args.output).parent.mkdir(parents=True, exist_ok=True)
adata.write_zarr(args.output)
log(f"written to {args.output}")
