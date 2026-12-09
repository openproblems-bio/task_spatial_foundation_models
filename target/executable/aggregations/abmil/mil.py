"""Multiple instance learning on the cell embeddings of a sample, shared by the aggregations
`abmil` (gated attention pooling, Ilse et al. 2018) and `mil_mean` (mean pooling): the same
network, standardization, training and early stopping, apart from how the cells of a sample
are pooled.

A model learns from the labels, so it never embeds a sample it was trained on. For each split
of the solution into halves, a model is trained on one half and embeds the other (the held-out
embeddings, for the metrics of the halves); for each fold of its cross-validation, a model is
trained on the other folds and predicts the fold (the held-out predictions, for
`balanced_accuracy`).
"""

import copy

import anndata as ad
import numpy as np
import pandas as pd
import sklearn.model_selection
import torch


class MIL(torch.nn.Module):
  """The cells of a sample pooled into one vector, then a linear classifier. `attention`:
  weighted by a gated attention learned with the classifier (Ilse et al. 2018); `mean`: the
  mean of the cells, with the same projection of the cells."""

  def __init__(self, n_dims, hidden_dim, n_labels, pooling):
    super().__init__()
    self.pooling = pooling
    if pooling == "attention":
      self.attention_v = torch.nn.Linear(n_dims, hidden_dim)
      self.attention_u = torch.nn.Linear(n_dims, hidden_dim)
      self.attention_w = torch.nn.Linear(hidden_dim, 1)
    self.classifier = torch.nn.Linear(n_dims, n_labels)

  def embed(self, cells):
    """The embedding of a sample: the attention-weighted sum, or the mean, of its cells."""
    if self.pooling == "mean":
      return cells.mean(dim=0)
    gate = torch.tanh(self.attention_v(cells)) * torch.sigmoid(self.attention_u(cells))
    attention = torch.softmax(self.attention_w(gate), dim=0)
    return (attention * cells).sum(dim=0)

  def forward(self, cells):
    return self.classifier(self.embed(cells))


class Trainer:
  """Trains a model on some samples and applies it to others."""

  def __init__(self, X, cells_of, y, donors, n_labels, par, pooling, device):
    self.X, self.cells_of, self.y, self.donors = X, cells_of, y, donors
    self.n_labels, self.par, self.pooling, self.device = n_labels, par, pooling, device

  def bag(self, sample, mean, std, rng=None):
    """The standardized cells of a sample; at most `max_cells` random ones if `rng` is given."""
    cells = self.cells_of[sample]
    if rng is not None and len(cells) > self.par["max_cells"]:
      cells = rng.choice(cells, self.par["max_cells"], replace=False)
    return torch.from_numpy((self.X[cells] - mean) / std).to(self.device)

  def validation_split(self, train, seed):
    """About `validation_fraction` of the training donors, stratified by label, to stop the
    training early; None if a label has fewer than 2 training donors."""
    y, donors = self.y[train], self.donors[train]
    donors_per_label = pd.Series(donors).groupby(y).nunique()
    n_splits = int(round(1 / self.par["validation_fraction"]))
    if len(donors_per_label) < 2 or donors_per_label.min() < 2:
      return train, None
    cv = sklearn.model_selection.StratifiedGroupKFold(n_splits=min(n_splits, donors_per_label.min()), shuffle=True, random_state=seed)
    fit, validation = next(cv.split(np.zeros(len(train)), y, groups=donors))
    return train[fit], train[validation]

  def fit(self, train, seed):
    """A model trained on the samples `train`, with the standardization of their cells.
    Training stops after `patience` epochs without a lower validation loss, and the weights
    with the lowest validation loss are kept; without a validation set, it runs for
    `max_epochs`. Returns the model, the standardization and the number of epochs."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    train_cells = np.concatenate([self.cells_of[s] for s in train])
    mean = self.X[train_cells].mean(axis=0)
    std = self.X[train_cells].std(axis=0)
    std[std == 0] = 1
    model = MIL(self.X.shape[1], self.par["hidden_dim"], self.n_labels, self.pooling).to(self.device)
    train_labels = np.unique(self.y[train])
    # with very few samples, a training set can have a single label: nothing to learn, so
    # the model stays as initialized
    if len(train_labels) < 2:
      return model, (mean, std), 0
    fit, validation = self.validation_split(train, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=self.par["learning_rate"], weight_decay=self.par["weight_decay"])
    # the labels weigh equally, however many training samples have them
    counts = np.bincount(self.y[fit], minlength=self.n_labels).astype(np.float32)
    weights = np.where(counts > 0, len(fit) / (len(np.unique(self.y[fit])) * np.maximum(counts, 1)), 0)
    loss_function = torch.nn.CrossEntropyLoss(weight=torch.from_numpy(weights.astype(np.float32)).to(self.device))
    # the validation bags are drawn once, so that their loss only changes with the model
    validation_bags = [self.bag(s, mean, std, np.random.default_rng(seed + 1)) for s in validation] if validation is not None else []
    best_loss, best_state, best_epoch, epoch = np.inf, None, 0, 0
    for epoch in range(1, self.par["max_epochs"] + 1):
      model.train()
      for sample in rng.permutation(fit):
        optimizer.zero_grad()
        loss = loss_function(model(self.bag(sample, mean, std, rng))[None], torch.tensor([self.y[sample]], device=self.device))
        loss.backward()
        optimizer.step()
      if validation is None:
        continue
      model.eval()
      with torch.no_grad():
        logits = torch.stack([model(b) for b in validation_bags])
        loss = float(loss_function(logits, torch.from_numpy(self.y[validation]).to(self.device)))
      if loss < best_loss:
        best_loss, best_state, best_epoch = loss, copy.deepcopy(model.state_dict()), epoch
      elif epoch - best_epoch >= self.par["patience"]:
        break
    if best_state is not None:
      model.load_state_dict(best_state)
      epoch = best_epoch
    return model, (mean, std), epoch

  def apply(self, model, standardization, samples):
    """The embeddings of the samples, with all their cells, and their label probabilities."""
    model.eval()
    with torch.no_grad():
      embeddings = torch.stack([model.embed(self.bag(s, *standardization)) for s in samples])
      probabilities = torch.softmax(model.classifier(embeddings), dim=1)
    return embeddings.cpu().numpy().astype(np.float64), probabilities.cpu().numpy().astype(np.float64)


def run(par, meta, pooling):
  print(">> Read input", flush=True)
  dataset = ad.read_zarr(par["input_dataset"])
  embedding = ad.read_zarr(par["input_embedding"])
  solution = ad.read_zarr(par["input_solution"])

  assert (embedding.obs_names == dataset.obs_names).all(), "the cells of the embedding and the dataset differ"
  assert "split_repeats" in solution.uns, "the solution has no halves: rerun process_dataset"
  assert "cv_repeats" in solution.uns, "the solution has no cross-validation folds: rerun process_dataset"

  X = np.asarray(embedding.obsm["X_emb"], dtype=np.float32)
  samples = solution.obs_names.to_numpy()
  labels = np.unique(solution.obs["label"].astype(str))
  y = pd.Categorical(solution.obs["label"].astype(str), categories=labels).codes.astype(np.int64)
  donors = solution.obs["donor_id"].astype(str).to_numpy() if "donor_id" in solution.obs else samples
  cells_of = pd.Series(np.arange(len(X))).groupby(dataset.obs["sample_id"].astype(str).to_numpy()).apply(np.asarray)
  missing = set(samples) - set(cells_of.index)
  assert not missing, f"the dataset has no cells of samples {sorted(missing)}"
  cells_of = [cells_of[s] for s in samples]
  device = "cuda" if torch.cuda.is_available() else "cpu"
  trainer = Trainer(X, cells_of, y, donors, len(labels), par, pooling, device)
  n_repeats = int(solution.uns["split_repeats"])
  print(f"{len(samples)} samples, labels {dict(zip(labels, np.bincount(y).tolist()))}, {X.shape[1]} dimensions, {pooling} pooling, on {device}", flush=True)

  splits = {}
  probabilities = np.zeros((len(samples), len(labels)))
  print(f">> Train on one half of the donors and embed the other, for {n_repeats} x 2 halves", flush=True)
  for repeat in range(n_repeats):
    half_of = solution.obs[f"half_{repeat}"].to_numpy()
    for half in (0, 1):
      i = 2 * repeat + half
      held_out, train = np.flatnonzero(half_of == half), np.flatnonzero(half_of != half)
      model, standardization, epochs = trainer.fit(train, par["seed"] + i)
      embeddings, p = trainer.apply(model, standardization, held_out)
      probabilities[held_out] += p
      splits[f"split_{repeat}_{half}"] = {
        "held_out": samples[held_out].astype(str),
        "predictions": labels[np.argmax(p, axis=1)].astype(str),
        "embedding": embeddings,
        "epochs": epochs,
      }
      print(f"half {i + 1} of {2 * n_repeats}: {epochs} epochs", flush=True)

  cv_splits = {}
  print(f">> Train on the other folds and predict each fold, for {solution.uns['cv_repeats']} repeats", flush=True)
  for repeat in range(int(solution.uns["cv_repeats"])):
    fold_of = solution.obs[f"cv_{repeat}"].to_numpy()
    for fold in np.unique(fold_of):
      held_out, train = np.flatnonzero(fold_of == fold), np.flatnonzero(fold_of != fold)
      model, standardization, epochs = trainer.fit(train, par["seed"] + 1000 + 10 * repeat + int(fold))
      _, p = trainer.apply(model, standardization, held_out)
      cv_splits[f"cv_{repeat}_{fold}"] = {
        "held_out": samples[held_out].astype(str),
        "predictions": labels[np.argmax(p, axis=1)].astype(str),
        "probabilities": p,
        "epochs": epochs,
      }
      print(f"repeat {repeat}, fold {fold}: {epochs} epochs", flush=True)

  print(">> Write output", flush=True)
  output = ad.AnnData(
    obs=pd.DataFrame(index=pd.Index(samples)),
    # the format needs one representation per sample: the mean predicted probability of
    # each label over the halves in which the sample was held out. The metrics use the
    # outputs of each split instead
    obsm={"X_emb": probabilities / n_repeats},
    uns={
      "dataset_id": embedding.uns["dataset_id"],
      "normalization_id": embedding.uns["normalization_id"],
      "method_id": embedding.uns["method_id"],
      "aggregation_id": meta["name"],
      "labels": labels.astype(str),
      "splits": splits,
      "cv_splits": cv_splits,
    },
  )
  print(output, flush=True)
  output.write_zarr(par["output"])
