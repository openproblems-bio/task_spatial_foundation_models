import anndata as ad
import numpy as np
import pandas as pd
import torch

## VIASH START
par = {
  "input_dataset": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
  "input_embedding": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/embedding.anndata.zarr",
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "output": "output.anndata.zarr",
  "epochs": 50,
  "max_cells": 1000,
  "hidden_dim": 128,
  "learning_rate": 0.0005,
  "weight_decay": 0.0001,
  "seed": 0,
}
meta = {
  "name": "abmil",
}
## VIASH END


class GatedAttentionMIL(torch.nn.Module):
  """Gated attention pooling of the cells of a sample, then a linear classifier (Ilse et al. 2018)."""

  def __init__(self, n_dims, hidden_dim, n_labels):
    super().__init__()
    self.attention_v = torch.nn.Linear(n_dims, hidden_dim)
    self.attention_u = torch.nn.Linear(n_dims, hidden_dim)
    self.attention_w = torch.nn.Linear(hidden_dim, 1)
    self.classifier = torch.nn.Linear(n_dims, n_labels)

  def embed(self, cells):
    """The embedding of a sample: the attention-weighted sum of the embeddings of its cells."""
    gate = torch.tanh(self.attention_v(cells)) * torch.sigmoid(self.attention_u(cells))
    attention = torch.softmax(self.attention_w(gate), dim=0)
    return (attention * cells).sum(dim=0)

  def forward(self, cells):
    return self.classifier(self.embed(cells))


print(">> Read input", flush=True)
dataset = ad.read_zarr(par["input_dataset"])
embedding = ad.read_zarr(par["input_embedding"])
solution = ad.read_zarr(par["input_solution"])

assert (embedding.obs_names == dataset.obs_names).all(), "the cells of the embedding and the dataset differ"
assert "split_repeats" in solution.uns, "the solution has no halves: rerun process_dataset"

X = np.asarray(embedding.obsm["X_emb"], dtype=np.float32)
samples = solution.obs_names.to_numpy()
labels = np.unique(solution.obs["label"].astype(str))
y = pd.Categorical(solution.obs["label"].astype(str), categories=labels).codes.astype(np.int64)
cells_of = pd.Series(np.arange(len(X))).groupby(dataset.obs["sample_id"].astype(str).to_numpy()).apply(np.asarray)
missing = set(samples) - set(cells_of.index)
assert not missing, f"the dataset has no cells of samples {sorted(missing)}"
cells_of = [cells_of[s] for s in samples]
device = "cuda" if torch.cuda.is_available() else "cpu"
n_repeats = int(solution.uns["split_repeats"])
print(f"{len(samples)} samples, labels {dict(zip(labels, np.bincount(y).tolist()))}, {X.shape[1]} dimensions, on {device}", flush=True)

splits = {}
probabilities = np.zeros((len(samples), len(labels)))
print(f">> Train on one half of the donors and embed the other, for {n_repeats} x 2 halves", flush=True)
for repeat in range(n_repeats):
  half_of = solution.obs[f"half_{repeat}"].to_numpy()
  for half in (0, 1):
    i = 2 * repeat + half
    held_out, train = np.flatnonzero(half_of == half), np.flatnonzero(half_of != half)
    rng = np.random.default_rng(par["seed"] + i)
    torch.manual_seed(par["seed"] + i)
    # standardize each dimension with the cells of the training samples
    train_cells = np.concatenate([cells_of[s] for s in train])
    mean = X[train_cells].mean(axis=0)
    std = X[train_cells].std(axis=0)
    std[std == 0] = 1

    def bag(sample, max_cells=None):
      cells = cells_of[sample]
      if max_cells is not None and len(cells) > max_cells:
        cells = rng.choice(cells, max_cells, replace=False)
      return torch.from_numpy((X[cells] - mean) / std).to(device)

    model = GatedAttentionMIL(X.shape[1], par["hidden_dim"], len(labels)).to(device)
    train_labels = np.unique(y[train])
    # with very few samples, a half can have a single label: nothing to learn, so the
    # model stays as initialized
    if len(train_labels) > 1:
      optimizer = torch.optim.Adam(model.parameters(), lr=par["learning_rate"], weight_decay=par["weight_decay"])
      # the labels weigh equally, however many training samples have them
      label_counts = np.bincount(y[train], minlength=len(labels)).astype(np.float32)
      weights = np.where(label_counts > 0, len(train) / (len(train_labels) * np.maximum(label_counts, 1)), 0)
      loss_function = torch.nn.CrossEntropyLoss(weight=torch.from_numpy(weights.astype(np.float32)).to(device))
      model.train()
      for epoch in range(par["epochs"]):
        for sample in rng.permutation(train):
          optimizer.zero_grad()
          loss = loss_function(model(bag(sample, par["max_cells"]))[None], torch.tensor([y[sample]], device=device))
          loss.backward()
          optimizer.step()

    # the held-out half, by a model that has not seen its labels: the embedding of each
    # sample and its predicted label
    model.eval()
    with torch.no_grad():
      embeddings = [model.embed(bag(s)) for s in held_out]
      p = torch.softmax(model.classifier(torch.stack(embeddings)), dim=1).cpu().numpy()
    probabilities[held_out] += p
    splits[f"split_{repeat}_{half}"] = {
      "held_out": samples[held_out].astype(str),
      "predictions": labels[np.argmax(p, axis=1)].astype(str),
      "embedding": torch.stack(embeddings).cpu().numpy().astype(np.float64),
    }
    print(f"split {i + 1} of {2 * n_repeats} done", flush=True)

print(">> Write output", flush=True)
output = ad.AnnData(
  obs=pd.DataFrame(index=pd.Index(samples)),
  # the format needs one representation per sample: the mean predicted probability of
  # each label over the splits in which the sample was held out. The metrics use the
  # embeddings of each split instead
  obsm={"X_emb": probabilities / n_repeats},
  uns={
    "dataset_id": embedding.uns["dataset_id"],
    "normalization_id": embedding.uns["normalization_id"],
    "method_id": embedding.uns["method_id"],
    "aggregation_id": meta["name"],
    "splits": splits,
  },
)
print(output, flush=True)
output.write_zarr(par["output"])
