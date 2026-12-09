import sys
import warnings

import numpy as np
import sklearn.decomposition
import sklearn.linear_model
import sklearn.metrics
import sklearn.model_selection
import sklearn.pipeline
import sklearn.preprocessing

## VIASH START
par = {
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "input_aggregated": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/aggregated.anndata.zarr",
  "output": "output.json",
  "max_components": 50,
  "inner_splits": 3,
  "regularization": [0.01, 0.1, 1, 10, 100],
  "seed": 0,
}
meta = {
  "name": "balanced_accuracy_halves",
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
import evaluation as ev

# with few samples, a label can have fewer donors than there are inner folds
warnings.filterwarnings("ignore", message="The least populated class in y")


def classifier(n_components, C=1.0):
  # no intercept and balanced class weights, as in balanced_accuracy: a representation
  # without information predicts the same label for every sample
  return sklearn.pipeline.make_pipeline(
    sklearn.preprocessing.StandardScaler(),
    sklearn.decomposition.PCA(n_components=n_components, random_state=par["seed"]),
    sklearn.linear_model.LogisticRegression(C=C, class_weight="balanced", fit_intercept=False, max_iter=1000),
  )


def fit_predict(X_train, y_train, donors_train, X_test):
  """Train on one half and predict the other. The scaling, the PCA and the regularization,
  chosen by an inner cross-validation grouped by donor, are fitted on the training half only."""
  labels = np.unique(y_train)
  if len(labels) == 1:
    return np.repeat(labels[0], len(X_test))
  # each label needs a donor in every inner fold
  donors_per_label = min(len(np.unique(donors_train[y_train == label])) for label in labels)
  n_inner = min(par["inner_splits"], donors_per_label)
  if n_inner < 2:
    n_components = max(1, min(par["max_components"], X_train.shape[1], len(X_train) - 1))
    return classifier(n_components).fit(X_train, y_train).predict(X_test)
  inner = sklearn.model_selection.StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=par["seed"])
  smallest_inner_train = min(len(train) for train, _ in inner.split(X_train, y_train, groups=donors_train))
  n_components = max(1, min(par["max_components"], X_train.shape[1], smallest_inner_train - 1))
  search = sklearn.model_selection.GridSearchCV(
    classifier(n_components),
    {"logisticregression__C": par["regularization"]},
    cv=inner,
    scoring="balanced_accuracy",
  )
  search.fit(X_train, y_train, groups=donors_train)
  return search.best_estimator_.predict(X_test)


print(">> Read input", flush=True)
solution, aggregated = ev.read_inputs(par)
y = solution.obs["label"].astype(str).to_numpy()
donors = ev.donors(solution)

per_split = {}
if "splits" in aggregated.uns:
  # an aggregation that learns from the labels, such as AB-MIL, predicted the held-out
  # half with its own classifier, trained on the other half
  print(">> Score the predictions of the held-out halves", flush=True)
  for name, held_out, _, predictions in ev.halves(solution, aggregated):
    per_split[name] = float(sklearn.metrics.balanced_accuracy_score(y[held_out], predictions))
else:
  print(">> Train on one half and predict the other", flush=True)
  X = np.asarray(aggregated[solution.obs_names].obsm["X_emb"], dtype=np.float64)
  for repeat in range(int(solution.uns["split_repeats"])):
    half_of = solution.obs[f"half_{repeat}"].to_numpy()
    for half in (0, 1):
      test, train = half_of == half, half_of != half
      y_pred = fit_predict(X[train], y[train], donors[train], X[test])
      per_split[f"split_{repeat}_{half}"] = float(sklearn.metrics.balanced_accuracy_score(y[test], y_pred))

print(">> Write output", flush=True)
ev.write_score(par["output"], aggregated, "balanced_accuracy_halves", per_split)
