import os
import pickle
import shutil
import sys
import tarfile
import tempfile
from argparse import Namespace

import anndata as ad
import numpy as np
import pandas as pd
import torch
from accelerate import Accelerator

## VIASH START
par = {
    "input": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
    "output": "output.anndata.zarr",
    "model": "uce-model-v5.zip",
    "nlayers": 33,
    "batch_size": None,
    "uce_dir": "/opt/UCE",
}
meta = {"name": "uce", "resources_dir": "src/utils"}
## VIASH END

sys.path.append(os.path.abspath(meta["resources_dir"]))
from embedder_io import organism, read_dataset, require_var, unpack_model, write_embedding  # noqa: E402
from exit_codes import exit_non_applicable  # noqa: E402

# UCE has hard-coded relative paths, so it must run from inside a copy of its repo.
# Resolve our own paths first.
input_path = os.path.abspath(par["input"])
output_path = os.path.abspath(par["output"])
model_path = os.path.abspath(par["model"])

print(">>> Reading input...", flush=True)
adata = read_dataset(input_path)
species = {"homo_sapiens": "human", "mus_musculus": "mouse"}.get(organism(adata))
if species is None:
    exit_non_applicable(f"Species '{organism(adata)}' not supported by UCE")
require_var(adata, "feature_name", "UCE")

print(">>> Getting model files...", flush=True)
model_dir, model_temp = unpack_model(model_path)
print(f"Model directory: '{model_dir}': {os.listdir(model_dir)}", flush=True)

uce_run_dir = tempfile.TemporaryDirectory()
shutil.copytree(par["uce_dir"], uce_run_dir.name, dirs_exist_ok=True)
os.chdir(uce_run_dir.name)
sys.path.insert(0, uce_run_dir.name)
from data_proc.data_utils import (  # noqa: E402
    adata_path_to_prot_chrom_starts,
    get_spec_chrom_csv,
    get_species_to_pe,
    process_raw_anndata,
)
from evaluate import run_eval  # noqa: E402

work_dir = tempfile.TemporaryDirectory()
print(f"Working directory: '{work_dir.name}'", flush=True)

print(">>> Extracting protein embeddings...", flush=True)
with tarfile.open(os.path.join(model_dir, "protein_embeddings.tar.gz"), "r:gz") as f:
    f.extractall("./model_files")
protein_embeddings_dir = os.path.join("./model_files", "protein_embeddings")

# The following reimplements UCE.evaluate.AnndataProcessor, which does not fit
# the Open Problems setup (ported from task_batch_integration/methods/uce)
model_args = {
    "dir": work_dir.name + "/",
    "skip": True,
    "filter": False,  # keep all cells so the output lines up with the input
    "name": "input",
    "offset_pkl_path": os.path.join(model_dir, "species_offsets.pkl"),
    "spec_chrom_csv_path": os.path.join(model_dir, "species_chrom.csv"),
    "pe_idx_path": os.path.join(work_dir.name, "input_pe_row_idxs.pt"),
    "chroms_path": os.path.join(work_dir.name, "input_chroms.pkl"),
    "starts_path": os.path.join(work_dir.name, "input_starts.pkl"),
}

print(">>> Preprocessing data...", flush=True)
uce_input = ad.AnnData(X=adata.X, obs=adata.obs[[]])
uce_input.var_names = adata.var["feature_name"].astype(str).to_numpy()
uce_input.var_names_make_unique()
uce_input.write_h5ad(os.path.join(model_args["dir"], "input.h5ad"))

row = pd.Series()
row.path = "input.h5ad"
row.covar_col = np.nan
row.species = species

processed_adata, num_cells, num_genes = process_raw_anndata(
    row=row,
    h5_folder_path=model_args["dir"],
    npz_folder_path=model_args["dir"],
    scp="",
    skip=model_args["skip"],
    additional_filter=model_args["filter"],
    root=model_args["dir"],
)
assert num_cells == adata.n_obs, f"UCE kept {num_cells} of {adata.n_obs} cells"

print(">>> Generating indexes...", flush=True)
species_to_pe = get_species_to_pe(protein_embeddings_dir)
with open(model_args["offset_pkl_path"], "rb") as f:
    species_to_offsets = pickle.load(f)
gene_to_chrom_pos = get_spec_chrom_csv(model_args["spec_chrom_csv_path"])
spec_pe_genes = list(species_to_pe[species].keys())
offset = species_to_offsets[species]
pe_row_idxs, dataset_chroms, dataset_pos = adata_path_to_prot_chrom_starts(
    processed_adata, species, spec_pe_genes, gene_to_chrom_pos, offset
)
torch.save({model_args["name"]: pe_row_idxs}, model_args["pe_idx_path"])
with open(model_args["chroms_path"], "wb+") as f:
    pickle.dump({model_args["name"]: dataset_chroms}, f)
with open(model_args["starts_path"], "wb+") as f:
    pickle.dump({model_args["name"]: dataset_pos}, f)

print(f">>> Running the {par['nlayers']}-layer model...", flush=True)
model_parameters = Namespace(
    token_dim=5120,
    d_hid=5120,
    nlayers=par["nlayers"],
    output_dim=1280,
    multi_gpu=False,
    token_file=os.path.join(model_dir, "all_tokens.torch"),
    dir=model_args["dir"],
    pad_length=1536,
    sample_size=1024,
    cls_token_idx=3,
    CHROM_TOKEN_OFFSET=143574,
    chrom_token_right_idx=2,
    chrom_token_left_idx=1,
    pad_token_idx=0,
)
if par["nlayers"] == 4:
    model_parameters.model_loc = os.path.join(model_dir, "4layer_model.torch")
    model_parameters.batch_size = par["batch_size"] or 100
else:
    model_parameters.model_loc = os.path.join(model_dir, "33l_8ep_1024t_1280.torch")
    model_parameters.batch_size = par["batch_size"] or 25

accelerator = Accelerator(project_dir=model_args["dir"])
accelerator.wait_for_everyone()
run_eval(
    adata=processed_adata,
    name=model_args["name"],
    pe_idx_path=model_args["pe_idx_path"],
    chroms_path=model_args["chroms_path"],
    starts_path=model_args["starts_path"],
    shapes_dict={model_args["name"]: (num_cells, num_genes)},
    accelerator=accelerator,
    args=model_parameters,
)

print(">>> Writing output...", flush=True)
embedded = ad.read_h5ad(os.path.join(model_args["dir"], "input_uce_adata.h5ad"))
assert list(embedded.obs_names) == list(adata.obs_names), "UCE reordered the cells"
write_embedding(adata, embedded.obsm["X_uce"], meta["name"], output_path)

work_dir.cleanup()
uce_run_dir.cleanup()
print(">>> Done!", flush=True)
