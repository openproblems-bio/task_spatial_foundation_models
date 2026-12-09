import sys
import warnings

import lifelines
import numpy as np
import pandas as pd
import sklearn.model_selection
import sksurv.metrics

## VIASH START
par = {
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "input_aggregated": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/aggregated.anndata.zarr",
  "output": "output.json",
  "n_repeats": 3,
  "max_components": 10,
  "penalizers": [0.01, 0.1, 1, 10],
  "tau_quantile": 0.8,
  "seed": 0,
}
meta = {
  "name": "probe_survival",
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
import evaluation as ev

warnings.filterwarnings("ignore", category=lifelines.exceptions.ConvergenceWarning)
warnings.filterwarnings("ignore", message=".*delta contains nan value.*")

print(">> Read input", flush=True)
solution, aggregated = ev.read_inputs(par)
types = dict(zip(solution.uns.get("outcomes", []), solution.uns.get("outcome_types", [])))
outcomes = [name for name, kind in types.items() if kind == "survival" and ev.applicable(solution, f"outcome_{name}")]
if not outcomes:
  ev.not_applicable("the solution has no survival outcome with at least 50 events")
print("outcomes:", outcomes, flush=True)
spec = {**ev.representation_spec(aggregated), "max_components": par["max_components"]}
log = ev.PreprocessingLog()

print(">> Average the representations of the samples of each donor", flush=True)
obs = solution.obs.assign(donor=ev.donors(solution), study=ev.studies(solution))
X_samples = pd.DataFrame(np.asarray(aggregated[solution.obs_names].obsm["X_emb"], dtype=np.float64), index=obs.index)
X_donors = X_samples.groupby(obs["donor"].to_numpy()).mean()
donor_obs = obs.groupby("donor", observed=True).first().reindex(X_donors.index)


def clinical_matrix(train, test):
  """The clinical variables of the donors, encoded on the training donors: continuous ones
  standardized, ordinal ones as standardized codes, the others one-hot; missing values get
  the training mean, which is 0 after standardizing."""
  columns = []
  for name in solution.uns.get("survival_clinical", []):
    column = donor_obs[name]
    if isinstance(column.dtype, pd.CategoricalDtype) and column.cat.ordered:
      column = column.cat.codes.where(column.cat.codes >= 0).astype(float)
    if pd.api.types.is_numeric_dtype(column):
      values = column.to_numpy(dtype=float)
      mean, std = np.nanmean(values[train]), np.nanstd(values[train]) or 1.0
      columns.append(np.nan_to_num((values - mean) / std)[:, None])
    else:
      values = column.astype(str).to_numpy()
      levels = np.unique(values[train & (column.notna().to_numpy())])
      columns.append((values[:, None] == levels[None, 1:]).astype(float))
  M = np.concatenate(columns, axis=1) if columns else np.zeros((len(donor_obs), 0))
  return M[train], M[test]


def fit_cox(features, time, event, study, penalizer):
  frame = pd.DataFrame(features, columns=[f"x{i}" for i in range(features.shape[1])]).assign(time=time, event=event)
  strata = None
  if len(np.unique(study)) > 1:
    frame["study"], strata = study, ["study"]
  return lifelines.CoxPHFitter(penalizer=penalizer).fit(frame, "time", "event", strata=strata)


def risk(model, features):
  """The log partial hazard, up to a constant, which is all a C-index within a study needs."""
  return features @ model.params_.to_numpy()


def choose_penalizer(features, time, event, study, seed):
  """The penalty with the best Harrell's C in an inner 3-fold cross-validation."""
  if event.sum() < 6:
    return par["penalizers"][-1]
  inner = sklearn.model_selection.StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
  scores = []
  for penalizer in par["penalizers"]:
    fold_scores = []
    for train, test in inner.split(features, event):
      try:
        model = fit_cox(features[train], time[train], event[train], study[train], penalizer)
        fold_scores.append(lifelines.utils.concordance_index(time[test], -risk(model, features[test]), event[test]))
      except Exception:
        fold_scores.append(np.nan)
    scores.append(np.nanmean(fold_scores) if not np.all(np.isnan(fold_scores)) else -np.inf)
  return par["penalizers"][int(np.argmax(scores))]


def within_study_c(train_time, train_event, time, event, study, scores, tau):
  """Uno's and Harrell's C over pairs of donors of the same study, each study weighed by its
  number of comparable pairs; None without comparable pairs."""
  survival_train = np.array(list(zip(train_event.astype(bool), train_time)), dtype=[("event", bool), ("time", float)])
  uno, harrell, weights = [], [], []
  for s in np.unique(study):
    members = study == s
    if event[members].sum() == 0 or members.sum() < 2:
      continue
    # censored at τ: pairs are only compared before it
    t = np.minimum(time[members], tau)
    e = event[members].astype(bool) & (time[members] <= tau)
    survival_test = np.array(list(zip(e, t)), dtype=[("event", bool), ("time", float)])
    try:
      c, concordant, discordant, tied_risk, _ = sksurv.metrics.concordance_index_ipcw(survival_train, survival_test, scores[members], tau=tau)
      h = sksurv.metrics.concordance_index_censored(e, t, scores[members])[0]
    except ValueError:
      continue
    n_pairs = concordant + discordant + tied_risk
    if n_pairs > 0:
      uno.append(c)
      harrell.append(h)
      weights.append(n_pairs)
  if not weights:
    return None, None
  return float(np.average(uno, weights=weights)), float(np.average(harrell, weights=weights))


def dynamic_auc(train_time, train_event, time, event, scores, tau):
  try:
    survival_train = np.array(list(zip(train_event.astype(bool), train_time)), dtype=[("event", bool), ("time", float)])
    survival_test = np.array(list(zip(event.astype(bool), time)), dtype=[("event", bool), ("time", float)])
    return float(sksurv.metrics.cumulative_dynamic_auc(survival_train, survival_test, scores, [tau])[0][0])
  except ValueError:
    return None


per_outcome, per_split = {}, {}
for outcome in outcomes:
  time_all = donor_obs[f"{outcome}_time"].to_numpy(dtype=float)
  event_all = donor_obs[f"{outcome}_event"].to_numpy(dtype=float)
  known = ~np.isnan(time_all) & ~np.isnan(event_all)
  X, time, event = X_donors.to_numpy()[known], time_all[known], event_all[known].astype(int)
  study = donor_obs["study"].astype(str).to_numpy()[known]
  tau = float(np.quantile(time, par["tau_quantile"]))
  print(f">> {outcome}: {known.sum()} donors, {event.sum()} events, τ = {tau:.1f}", flush=True)
  with_clinical = bool(solution.uns.get("survival_clinical") is not None and len(solution.uns["survival_clinical"]))
  folds = {}
  n_folds = int(min(5, event.sum(), (1 - event).sum()))
  if n_folds < 2:
    print("too few events or censored donors for a cross-validation", flush=True)
    continue
  for repeat in range(par["n_repeats"]):
    cv = sklearn.model_selection.StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=par["seed"] + repeat)
    for fold, (train, test) in enumerate(cv.split(X, event)):
      preprocessor = ev.Preprocessor(**spec).fit(X[train])
      log.add(preprocessor)
      Z_train, Z_test = preprocessor.transform(X[train]), preprocessor.transform(X[test])
      scores = {}
      models = {"representation": (Z_train, Z_test)}
      if with_clinical:
        mask_train, mask_test = np.zeros(len(known), dtype=bool), np.zeros(len(known), dtype=bool)
        mask_train[np.flatnonzero(known)[train]], mask_test[np.flatnonzero(known)[test]] = True, True
        C_train, C_test = clinical_matrix(mask_train, mask_test)
        models["clinical"] = (C_train, C_test)
        models["combined"] = (np.c_[C_train, Z_train], np.c_[C_test, Z_test])
      for name, (F_train, F_test) in models.items():
        try:
          penalizer = choose_penalizer(F_train, time[train], event[train], study[train], par["seed"] + repeat)
          model = fit_cox(F_train, time[train], event[train], study[train], penalizer)
          r = risk(model, F_test)
        except Exception as error:
          print(f"repeat {repeat}, fold {fold}, {name}: the Cox model failed ({error})", flush=True)
          continue
        uno, harrell = within_study_c(time[train], event[train], time[test], event[test], study[test], r, tau)
        scores[name] = {"uno": uno, "harrell": harrell, "auc": dynamic_auc(time[train], event[train], time[test], event[test], r, tau)}
      folds[f"repeat_{repeat}_fold_{fold}"] = scores

  def mean_of(model, key):
    return ev.mean_or_none([f.get(model, {}).get(key) for f in folds.values()])

  details = {
    "c_representation": mean_of("representation", "uno"),
    "harrell_c_representation": mean_of("representation", "harrell"),
    "dynamic_auc_representation": mean_of("representation", "auc"),
    "n_donors": int(known.sum()),
    "n_events": int(event.sum()),
    "tau": tau,
  }
  if with_clinical:
    details.update({"c_clinical": mean_of("clinical", "uno"), "c_combined": mean_of("combined", "uno")})
    gains = {
      name: f["combined"]["uno"] - f["clinical"]["uno"]
      for name, f in folds.items()
      if f.get("combined", {}).get("uno") is not None and f.get("clinical", {}).get("uno") is not None
    }
    details["value"] = ev.mean_or_none(gains.values())
    split_values = gains
  else:
    details["value"] = details["c_representation"]
    split_values = {name: f.get("representation", {}).get("uno") for name, f in folds.items()}
  per_outcome[outcome] = details
  for name, value in split_values.items():
    per_split.setdefault(name, []).append(value)
  print(f"{outcome}: {details}", flush=True)

print(">> Write output", flush=True)
ev.write_score(
  par["output"], aggregated, meta["name"], {name: ev.mean_or_none(v) for name, v in per_split.items()},
  per_outcome=per_outcome, preprocessing=log.extras(),
)
