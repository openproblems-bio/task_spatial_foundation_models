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

* Evaluation v2: every metric now preprocesses a representation the same way, fitted on
  what it learns from (`src/utils/evaluation.py`, with unit checks in
  `src/utils/test_evaluation.py`, run with every metric's tests): features that do not
  vary dropped, z-scored, declared blocks of features weighed as one feature each,
  projected on up to 50 principal components. `cell_type_mean_proportions` declares a block
  per cell type and one for the proportions, and `gloscope` and `mofa` declare their output
  as coordinates, which are only centered.

* The probes are trained on cross-validation folds grouped by study, and the scores of ranks
  and neighbours are computed in the held-out halves of the donors, so every metric exists
  once. `process_dataset` writes 3 repeats of 5 folds, stratified by label and grouped by
  study (`--obs_study`, default `dataset_id`; studies that share a donor are one group), or
  by donor if fewer than 5 groups have every label (`.uns["cv_grouping"]`). It also records
  which metrics the dataset has enough donors for (`.uns["applicability"]`); a metric that
  fails its threshold exits with code 99. `--ignore_applicability` runs them all, for tests.

* Categorical targets are now scored by the mAP@R of the samples of other donors ranked by
  distance, corrected for chance with 200 permutations of the target within the strata the
  metric conditions on: (mAP@R - null) / (1 - null). Ties count with their expected value
  over all orders, so that a representation without information scores 0. The
  5-nearest-neighbour vote of SPARE is an extra field. Renamed `knn_label_halves` to
  `map_label_halves` and `knn_batch_excess_halves` to `map_batch_excess_halves`, and added
  `map_label_within_study_halves`, which only compares samples of the same study.
  Removed `knn_label`, `knn_batch`, `knn_batch_halves`, `knn_batch_excess` and
  `balanced_accuracy_halves`.

* `balanced_accuracy` is now a probe on the cross-validation folds (logistic regression, C
  chosen by an inner cross-validation grouped as the outer one), with the AUROC and the
  balanced accuracy of each study as extra fields; for `abmil` and `mil_mean`, it scores
  their own predictions of each fold.

* Outcomes are typed: `process_dataset` takes `--obs_outcomes` as `name:type[:spec]`
  (binary, nominal, ordinal with its levels, continuous, or survival with its time and
  event columns), keeps `--obs_covariates` with automatic types, adds `--obs_sex` as a
  nominal outcome, and takes `--survival_clinical`. Added the probes `probe_categorical`,
  `probe_ordinal` (ordinal C-index), `probe_continuous` (Spearman correlation) and
  `probe_survival` (Uno's C within study of a Cox model of donors, or its gain over a
  clinical-only model). `knn_covariates_halves` now compares samples of the same label
  only, and scores each outcome by its type, corrected for chance.

* Added `aggregations/mil_mean`, AB-MIL with the attention replaced by the mean, as its
  like-for-like control: both now share `src/utils/mil.py`, stop early on a fifth of the
  training donors (at most 100 epochs, patience 10), and are also trained on the
  cross-validation folds, whose predictions they keep in `.uns["cv_splits"]`.

* Added the control `clinical_variables`: each cell embedded by the other clinical variables
  of its sample.

* Added consistency metrics: `data_processors/perturb_samples` adds perturbed copies of each
  sample (two halves of its cells, and subsamples of 50, 100 and 200 cells), which
  `run_benchmark` aggregates with the samples (`--consistency`, default true) for
  `split_half_rank_halves` and `invariance_cells_halves`; `replicate_rank_halves` ranks
  samples of the same donor and label (`--obs_replicate_group`).

* Each metric's config tags it `ranked` or `diagnostic` (`role`), and
  `scripts/report/paired_comparisons.py` compares each row with a reference row on the same
  splits, with the corrected resampled t-test, and ranks the rows over datasets.

* `replicate_rank_halves` scores each kind of pair of samples of a donor separately (`same_region`,
  `core_vs_border`, `serial`, `cross_study_or_assay`, `other`), with `same_region` as the
  headline if there are enough pairs, and reports the median distance between partners as a
  ratio to that between samples of the same label of other donors; `split_half_rank_halves`
  reports the same ratio for the two halves of a sample (`split_half_ratio_same_label`). The
  CRC loader (`scripts/create_resources/cellxgene_source_h5ad.py`, from the
  `combat-full-dataset` branch) derives `replicate_group` (donor and time point) and
  `replicate_region` (core, border, unspecified or possibly normal), which `process_dataset`
  passes on with `--obs_replicate_group` and `--obs_replicate_region`.

* Added the directional metrics `direction_coherence` and `direction_probe`, on datasets of
  paired samples (`--obs_pair_id`, `--obs_pair_role` in `process_dataset`), and
  `scripts/create_resources/crc_paired.py`, which builds a tumor and normal version of the
  CRC atlas by reading only the selected cells of the CELLxGENE file over HTTP.


* The permutation nulls of the ranking and neighbour scores shuffle the values between donors
  (the samples of a donor that share a value as one unit), as the label and most clinical
  variables are the same for all samples of a donor; shuffling single samples biased the
  null, as the samples of a donor are never compared with each other. `probe_ordinal` and
  `probe_continuous` correct for chance with the truth shuffled within each fold: a model
  without information predicts the mean of its training folds, which pooled orders the
  samples against the truth.

* `process_dataset` merges an ordinal level of fewer than 20 donors into an adjacent level
  (binary and nominal values of fewer donors are still missing), records how many donors
  were merged or set to missing (`.uns["outcome_rare_values"]`), and reports the size and
  label balance of each cross-validation fold and the adjusted Rand index between the
  repeats (`.uns["cv_folds_summary"]`, `.uns["cv_repeat_ari"]`).

* `probe_survival` records the number of principal components and the variance they explain,
  as every metric does. A unit check shows that scores with ties equal their mean over random
  orders of the tied samples.

* `scripts/run_benchmark/run_crc_vm.sh` and `labels_vm.config`: the CRC benchmark on a single
  machine with GPUs.
