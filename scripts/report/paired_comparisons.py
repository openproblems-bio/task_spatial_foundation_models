# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas", "pyyaml", "scipy"]
# ///
"""Paired comparisons of the results of `run_benchmark` with a reference row.

Every metric is computed on the same splits for every row of a dataset (the held-out halves,
or the repeats of the cross-validation), so a row is compared with the reference row split
by split: d_j is the difference of their scores on split j. The mean difference is tested
with the corrected resampled t-test of Nadeau & Bengio (2003), which accounts for the
overlap of the training sets of the splits:

    t = mean(d) / sqrt((1 / J + n_test / n_train) * var(d)),  with J - 1 degrees of freedom

where J is the number of splits, and n_test / n_train is 1 for the halves and 1 / 4 for 5-fold
cross-validation. Across datasets, the rows are ranked by each metric within each dataset
(rank 1 is best, given the direction of the metric) and the ranks averaged.

Usage, with the results directories of one or more runs (each with `score_uns.yaml` and
`metric_configs.yaml`):

    uv run scripts/report/paired_comparisons.py temp/results/crc_v2/results \\
      --reference pca:pseudobulk --output comparisons.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats
import yaml

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("results", nargs="+", help="Results directories of run_benchmark.")
parser.add_argument("--reference", default="pca:pseudobulk", help="The reference row, as method:paramset.")
parser.add_argument("--output", help="Write the comparisons as CSV to this file.")
parser.add_argument("--output_ranks", help="Write the mean ranks over datasets as CSV to this file.")
args = parser.parse_args()


def test_ratio(split_names):
  """n_test / n_train of the splits: halves hold out one of two, 5-fold CV one of five."""
  return 1.0 if all(name.startswith("split_") for name in split_names) else 1 / 4


def corrected_t_test(d, ratio):
  """The corrected resampled t-test of the differences `d`; NaN without variance."""
  J = len(d)
  variance = np.var(d, ddof=1) if J > 1 else 0.0
  if J < 2 or variance == 0:
    return np.nan, np.nan
  t = np.mean(d) / np.sqrt((1 / J + ratio) * variance)
  return float(t), float(2 * scipy.stats.t.sf(abs(t), df=J - 1))


rows = []
maximize = {}
for directory in args.results:
  directory = Path(directory)
  for config in yaml.safe_load((directory / "metric_configs.yaml").read_text()):
    for metric in config.get("info", {}).get("metrics", []):
      maximize[metric["name"]] = metric.get("maximize", True)
  for score in yaml.safe_load((directory / "score_uns.yaml").read_text()):
    for metric_id, value in zip(score["metric_ids"], score["metric_values"]):
      rows.append({
        "dataset_id": score["dataset_id"],
        "method_id": score["method_id"],
        "paramset": score.get("paramset_name") or "",
        "metric_id": metric_id,
        "value": value,
        "per_split": score.get("per_split") or {},
      })
scores = pd.DataFrame(rows)
reference_method, _, reference_paramset = args.reference.partition(":")

comparisons = []
for (dataset_id, metric_id), group in scores.groupby(["dataset_id", "metric_id"]):
  reference = group[(group["method_id"] == reference_method) & (group["paramset"] == reference_paramset)]
  if reference.empty:
    print(f"{dataset_id}, {metric_id}: no reference row {args.reference}, skipped")
    continue
  reference_splits = reference.iloc[0]["per_split"]
  for _, row in group.iterrows():
    shared = sorted(
      name for name in set(row["per_split"]) & set(reference_splits)
      if row["per_split"][name] is not None and reference_splits[name] is not None
    )
    d = np.array([row["per_split"][name] - reference_splits[name] for name in shared], dtype=float)
    t, p = corrected_t_test(d, test_ratio(shared)) if len(d) else (np.nan, np.nan)
    comparisons.append({
      "dataset_id": dataset_id,
      "metric_id": metric_id,
      "method_id": row["method_id"],
      "paramset": row["paramset"],
      "value": row["value"],
      "reference_value": reference.iloc[0]["value"],
      "mean_difference": float(d.mean()) if len(d) else np.nan,
      "n_splits": len(d),
      "t": t,
      "p_value": p,
      # positive if the row is better than the reference, given the direction of the metric
      "better": (np.sign(d.mean()) * (1 if maximize.get(metric_id, True) else -1)) if len(d) else np.nan,
    })
comparisons = pd.DataFrame(comparisons)

scores["rank"] = scores.groupby(["dataset_id", "metric_id"])["value"].rank(method="average", ascending=False)
flip = ~scores["metric_id"].map(maximize).fillna(True).astype(bool)
scores.loc[flip, "rank"] = scores[flip].groupby(["dataset_id", "metric_id"])["value"].rank(method="average", ascending=True)
ranks = scores.pivot_table(index=["method_id", "paramset"], columns="metric_id", values="rank", aggfunc="mean")
ranks["mean_rank"] = ranks.mean(axis=1)
ranks = ranks.sort_values("mean_rank")

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)
print(comparisons.drop(columns=["better"]).round(3).to_string(index=False))
print()
print("Mean rank over datasets (1 is best):")
print(ranks.round(2).to_string())
if args.output:
  comparisons.to_csv(args.output, index=False)
if args.output_ranks:
  ranks.to_csv(args.output_ranks)
