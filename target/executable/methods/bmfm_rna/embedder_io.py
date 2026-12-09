"""Shared input/output for the foundation-model methods."""
import os
import tarfile
import tempfile
import zipfile

import anndata as ad
import numpy as np
import pandas as pd


def read_dataset(path):
    """Read a dataset (.h5ad or .zarr) with raw counts in X."""
    adata = ad.read_zarr(path) if path.rstrip("/").endswith(".zarr") else ad.read_h5ad(path)
    # Build a new object rather than assigning X from a layer and deleting the
    # layers: from anndata 0.13 on, X then still points at the deleted layer.
    return ad.AnnData(
        X=adata.layers["counts"],
        obs=_plain_strings(adata.obs),
        var=_plain_strings(adata.var),
        uns=dict(adata.uns),
    )


def _plain_strings(df):
    """Store string indices and columns as plain Python strings (object dtype).

    Datasets written with pandas 3 hold nullable strings, which the older anndata in
    some images refuses to write into the intermediate files of a method (e.g. UCE's
    and Geneformer's h5ad inputs). Categorical columns keep their categories as
    plain strings too.
    """
    df = df.copy()
    df.index = pd.Index(df.index.astype(str), dtype=object)
    for column in df.columns:
        values = df[column]
        if isinstance(values.dtype, pd.CategoricalDtype):
            if pd.api.types.is_string_dtype(values.cat.categories.dtype):
                df[column] = values.cat.rename_categories(
                    pd.Index(values.cat.categories.astype(str), dtype=object)
                )
        elif pd.api.types.is_string_dtype(values.dtype):
            df[column] = values.astype(object)
    return df


def write_embedding(adata, embedding, method_id, path):
    """Write a cell embedding aligned with adata.obs_names."""
    embedding = np.asarray(embedding, dtype=np.float64)
    assert embedding.shape[0] == adata.n_obs, (
        f"{embedding.shape[0]} embeddings for {adata.n_obs} cells"
    )
    output = ad.AnnData(
        # plain object strings: some images (e.g. scGPT's) refuse to write the
        # nullable string index that pandas 3 produces (e.g. in the pseudobulk input)
        obs=pd.DataFrame(index=pd.Index(adata.obs_names.astype(str), dtype=object)),
        obsm={"X_emb": embedding},
        uns={
            "dataset_id": adata.uns["dataset_id"],
            "normalization_id": adata.uns["normalization_id"],
            "method_id": method_id,
        },
    )
    print(output, flush=True)
    if path.rstrip("/").endswith(".zarr"):
        # _viash.yaml sets ANNDATA_AUTO_SHARD_ZARR_V3=1 in every image, which fails
        # when an older anndata (e.g. scPRINT-2's) writes its default zarr format 2
        if hasattr(ad.settings, "zarr_write_format"):
            ad.settings.zarr_write_format = 3
        output.write_zarr(path)
    else:
        output.write_h5ad(path, compression="gzip")


def unpack_model(path):
    """Return (model_dir, tempdir) for a model directory, .zip or .tar.gz.

    Keep the returned tempdir referenced until the model is no longer needed.
    """
    if os.path.isdir(path):
        return path, None
    temp = tempfile.TemporaryDirectory()
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as f:
            f.extractall(temp.name)
    elif path.endswith((".tar.gz", ".tgz")) and tarfile.is_tarfile(path):
        with tarfile.open(path, "r:gz") as f:
            f.extractall(temp.name)
    else:
        raise ValueError(f"'{path}' is not a directory, .zip or .tar.gz")
    # Archives often wrap everything in a single top-level directory
    entries = os.listdir(temp.name)
    if len(entries) == 1 and os.path.isdir(os.path.join(temp.name, entries[0])):
        return os.path.join(temp.name, entries[0]), temp
    return temp.name, temp


def organism(adata):
    """The dataset organism, e.g. 'homo_sapiens', or None if not recorded."""
    return adata.uns.get("dataset_organism")


def require_human(adata, name):
    from exit_codes import exit_non_applicable

    if organism(adata) != "homo_sapiens":
        exit_non_applicable(
            f"{name} can only be used with human data (dataset_organism == '{organism(adata)}')"
        )


def require_var(adata, column, name):
    """Exit as non-applicable if an optional var column (e.g. feature_id) is missing."""
    from exit_codes import exit_non_applicable

    if column not in adata.var:
        exit_non_applicable(f"{name} needs var['{column}'], which this dataset does not have")
