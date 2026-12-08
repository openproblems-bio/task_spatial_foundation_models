import json
import os
import pickle
import sys
import tempfile
import urllib.request

import numpy as np
import scipy.sparse as sp
import torch
from huggingface_hub import hf_hub_download
from transformers import BertConfig, BertModel

## VIASH START
par = {
    "input": "resources_test/task_spatial_foundation_models/combat/dataset.anndata.zarr",
    "output": "output.anndata.zarr",
    "batch_size": 32,
}
meta = {"name": "sccello", "resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from embedder_io import read_dataset, require_human, require_var, write_embedding  # noqa: E402

HF_REPO = "katarinayuan/scCello-zeroshot"
HF_REVISION = "e59304e5f49d661b7bd142e9b926737e34ae222d"
GITHUB_REVISION = "767585b6cc2ef5a3e03234164c665e751a432194"
VOCAB_URL = f"https://raw.githubusercontent.com/DeepGraphLearning/scCello/{GITHUB_REVISION}/data/token_vocabulary/"
MAX_LENGTH = 2048

print(">>> Reading input", flush=True)
adata = read_dataset(par["input"])
require_human(adata, "scCello")
require_var(adata, "feature_id", "scCello")

print(">>> Getting model files", flush=True)
temp = tempfile.TemporaryDirectory()
vocab = {}
for name in ["token_dictionary", "gene_median_dictionary"]:
    path = os.path.join(temp.name, f"{name}.pkl")
    urllib.request.urlretrieve(VOCAB_URL + f"{name}.pkl", path)
    with open(path, "rb") as f:
        vocab[name] = pickle.load(f)
token_dict = vocab["token_dictionary"]
gene_medians = vocab["gene_median_dictionary"]
cls_token = len(token_dict)  # appended at load time by scCello (data_loading.py)

with open(hf_hub_download(HF_REPO, "config.json", revision=HF_REVISION)) as f:
    config = json.load(f)
state_dict = torch.load(
    hf_hub_download(HF_REPO, "pytorch_model.bin", revision=HF_REVISION),
    map_location="cpu",
    weights_only=True,
)

print(">>> Building the model", flush=True)
# scCello's encoder is a standard BERT except for its embedding layer, which
# adds three single-row embeddings (always index 0: tf_class, tf_superclass,
# expbin) to the token and position embeddings
# (model_prototype_contrastive.PrototypeContrastiveEmbeddings). A stock BERT
# adds one token type embedding (index 0) instead, so their sum is equivalent.
bert_config = BertConfig(
    vocab_size=config["vocab_size"],
    hidden_size=config["hidden_size"],
    num_hidden_layers=config["num_hidden_layers"],
    num_attention_heads=config["num_attention_heads"],
    intermediate_size=config["intermediate_size"],
    hidden_act=config["hidden_act"],
    max_position_embeddings=config["max_position_embeddings"],
    layer_norm_eps=config["layer_norm_eps"],
    pad_token_id=config["pad_token_id"],
    type_vocab_size=1,
)
model = BertModel(bert_config, add_pooling_layer=False)
weights = {k[len("bert."):]: v for k, v in state_dict.items() if k.startswith("bert.")}
legacy = [f"embeddings.{name}_embeddings.weight" for name in ("tf_class", "tf_superclass", "expbin")]
weights["embeddings.token_type_embeddings.weight"] = sum(weights.pop(k) for k in legacy)
# older transformers saved the position_ids buffer (0..2047), newer ones don't
position_ids = weights.pop("embeddings.position_ids", None)
if position_ids is not None:
    assert torch.equal(position_ids.flatten(), torch.arange(position_ids.numel())), "Unexpected position_ids"
missing, unexpected = model.load_state_dict(weights, strict=False)
missing = [k for k in missing if not k.endswith("position_ids")]
assert not missing and not unexpected, f"Weights don't match: missing={missing}, unexpected={unexpected}"
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device).eval()

print(">>> Tokenizing", flush=True)
# scCello's tokenisation (data/data_proc.py), vectorised: keep vocabulary
# genes, normalise each cell to 10,000 counts over them, divide by the gene
# medians, rank the expressed genes, prepend <cls> and truncate to 2048
gene_ids = adata.var["feature_id"].astype(str).str.replace(r"\.\d+$", "", regex=True).to_numpy()
_, first = np.unique(gene_ids, return_index=True)
cols = np.array(sorted(j for j in first if gene_ids[j] in token_dict and gene_ids[j] in gene_medians))
print(f"{len(cols)} of {adata.n_vars} genes are in the scCello vocabulary", flush=True)
x = sp.csr_matrix(adata.X[:, cols], dtype=np.float64)
totals = np.asarray(x.sum(axis=1)).ravel()
totals[totals == 0] = 1
medians = np.array([gene_medians[g] for g in gene_ids[cols]], dtype=np.float64)
x = (sp.diags(1e4 / totals) @ x @ sp.diags(1 / medians)).tocsr()
x.eliminate_zeros()
gene_tokens = np.array([token_dict[g] for g in gene_ids[cols]], dtype=np.int64)

print(">>> Embedding cells", flush=True)
embedding = np.zeros((adata.n_obs, config["hidden_size"]), dtype=np.float32)
with torch.no_grad():
    for start in range(0, adata.n_obs, par["batch_size"]):
        rows = range(start, min(start + par["batch_size"], adata.n_obs))
        seqs = []
        for i in rows:
            lo, hi = x.indptr[i], x.indptr[i + 1]
            order = np.argsort(-x.data[lo:hi], kind="stable")[: MAX_LENGTH - 1]
            seqs.append(np.concatenate([[cls_token], gene_tokens[x.indices[lo:hi][order]]]))
        length = max(len(s) for s in seqs)
        input_ids = np.zeros((len(seqs), length), dtype=np.int64)  # <pad> = 0
        for k, s in enumerate(seqs):
            input_ids[k, : len(s)] = s
        input_ids = torch.from_numpy(input_ids).to(device)
        hidden = model(input_ids=input_ids, attention_mask=(input_ids != 0).long()).last_hidden_state
        # the CLS token of the last layer, as in scCello's zero-shot evaluations
        embedding[start:start + len(seqs)] = hidden[:, 0].float().cpu().numpy()

print(">>> Writing output", flush=True)
write_embedding(adata, embedding, meta["name"], par["output"])
temp.cleanup()
