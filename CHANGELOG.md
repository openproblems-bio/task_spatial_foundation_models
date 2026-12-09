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

* Added the aggregations `max`, `gem` (generalized mean, p = 3, each dimension shifted
  by its minimum over the cells of the dataset) and `cell_type_mean_proportions` (the
  mean embedding of each cell type in a sample, then its cell type proportions).

* Added baselines without a foundation model:
  - `methods/cell_type_proportions`: the one-hot cell type of each cell, whose mean is
    the cell type proportions of a sample.
  - `data_processors/pseudobulk`: `run_benchmark` also runs every method on the
    pseudobulk of each dataset (one profile per sample), reported as `pseudobulk`, so
    that `pca` on it is a pseudobulk + PCA baseline. `--pseudobulk false` turns it off.

* `run_benchmark`: a method can limit the aggregations of its embedding with
  `info.aggregations`, and opt out of the pseudobulk input with `info.pseudobulk: false`.
  The controls are only aggregated by the mean, as other aggregations can add
  information of their own. A method with a single aggregation is reported without
  it, e.g. `cell_type_proportions` instead of `cell_type_proportions` / `mean`.

* Added the aggregations `gloscope` (the GloScope divergences between the cell
  distributions of the samples, on the first principal components of the embedding,
  placed by multidimensional scaling) and `mofa` (multicellular factor analysis, with
  the mean embedding of each cell type as a view), and the baseline method
  `hvg_expression` (the normalized expression of the most highly variable genes), so
  that `hvg_expression` / `mofa` is MOFAcell.

* Added two metrics of SPARE (Shitov et al. 2025), on the Euclidean distances between
  the sample representations: `knn_label`, how well the label of a sample is predicted
  from its 5 nearest samples (macro F1 rescaled so that 0 is chance), and `knn_batch`,
  1 minus the same for its technical variables. Unlike in `patpy`, a sample's own value
  is never used to predict it. `process_dataset` writes the technical variables that can
  be measured (`--obs_technical`, default `assay` and `dataset_id`) to the solution, and
  `knn_batch` only runs on datasets that have some. The control `technical_variables`
  embeds each cell by the technical variables of its sample, so that it marks the worst
  end of the batch mixing scale.

* `run_benchmark` also runs every method on the pseudobulk of each cell type in each
  sample (`data_processors/pseudobulk --by_cell_type`, at least 10 cells), aggregated by
  the mean and by `cell_type_mean_proportions`, which weighs each profile by its number
  of cells; reported as `cell_type_pseudobulk.<aggregation>`. Both pseudobulk inputs keep
  the assay of each profile.

* `run_benchmark`: `aggregation_methods.yaml` (or `--aggregation_methods`) lists the
  methods each aggregation runs on: `gloscope` and `mofa` only run on the reference
  methods `pca`, `hvg_expression`, `scvi`, `scgpt`, `geneformer` and `uce`. An
  aggregation that can only take some methods' embeddings lists them in its config
  (`info.methods`), as `pulsar` does for `uce`, replacing the fixed pairing of the two
  in the workflow. The test benchmark scripts only run the controls, the baselines,
  `scvi`, `scgpt` and `geneformer`.

* Samples of the same donor are now kept together: `process_dataset` writes the donor of
  each sample to the solution (`--obs_donor`, default `donor_id`), the cross-validation
  of `balanced_accuracy` is grouped by donor, and no kNN metric predicts a sample from
  another sample of its donor (unlike SPARE).

* `process_dataset` splits the donors into two halves, stratified by label, 8 times with
  a fixed seed (`--n_split_repeats`, `--split_seed`), and writes them to the solution
  (`.obs["half_<r>"]`). It also writes covariates (`--obs_covariates`), other
  sample-level variables than the label, skipping one that determines the label.

* Added metrics computed in each held-out half and averaged, with the score of each half
  and their standard deviation as extra fields: `balanced_accuracy_halves` (a logistic
  regression trained on the other half, with its scaling, PCA and regularization fitted
  on that half only), `knn_label_halves`, `knn_batch_halves`, `knn_batch_excess_halves`
  and `knn_covariates_halves` (the chance-corrected macro F1 or signed Spearman of
  predicting each covariate from the nearest samples). Added `knn_batch_excess`: how much
  better the technical variables are predicted than in 200 shuffles within each label,
  with the mean of the shuffles and the p-value as extra fields.

* Added the aggregation `abmil`, attention-based multiple instance learning (Ilse et al.
  2018): a gated attention network that pools the cell embeddings of a sample, trained on
  the labels. As it learns from the labels (`info.supervised`), it gets the solution, is
  trained on one half of each split and embeds the held-out half, and keeps for each
  split the held-out samples, their embeddings and its predictions (`.uns["splits"]`).
  Only the `_halves` metrics are run on it (`info.supports_supervised`); its
  `knn_label_halves` is flagged as supervised, and `balanced_accuracy_halves` scores its
  own predictions. It only runs on the reference methods, and uses a GPU if there is one.
