# task_spatial_foundation_models x.y.z

## NEW FUNCTIONALITY

* Created the task from `task_template`, with a first pipeline that runs end to end on the
  common test dataset:
  - `data_processors/process_dataset`: splits a common dataset into the cells to embed
    and the sample-level labels, from `--obs_label`. Only with `--random_label`, the
    samples are instead split at random into two groups as a placeholder label; without
    either, it fails. `workflows/process_datasets` passes both on, per dataset.
  - `methods/pca`: PCA of the normalized expression of the most highly variable genes.
  - `control_methods/no_information` (negative control: the same vector for every cell)
    and `control_methods/true_label_embedding` (positive control).
  - `aggregations/mean`: a new component type that turns a cell embedding into one
    vector per sample, here by averaging the cells of each sample.
  - `metrics/balanced_accuracy`: balanced accuracy of a logistic regression that predicts
    the sample label from the sample representations, in repeated stratified
    cross-validation. A representation without information scores exactly 1 divided by
    the number of labels.
  - `workflows/run_benchmark`: runs every aggregation on every method, and every metric
    on every aggregation. A combination of a method and an aggregation is reported as a
    paramset of the method; only these runs and the metric runs are listed in
    `runs.yaml`.
