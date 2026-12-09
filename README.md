# Foundation model sample representations

An [OpenProblems](https://openproblems.bio) task, created from
[`task_template`](https://github.com/openproblems-bio/task_template): how well do
sample-level representations, built by aggregating the cell embeddings of single-cell
foundation models, capture clinical variables such as tumor grade?

> [!NOTE]
> `scripts/create_readme.sh` overwrites this README with one generated from the configs,
> once the task is ready for it.

## The pipeline

```
common dataset
  -> data_processors/process_dataset   dataset.anndata.zarr  (cells, with .obs["sample_id"])
                                        solution.anndata.zarr (one row per sample, .obs["label"])
  -> data_processors/pseudobulk        (in run_benchmark) the same, one profile per sample
  -> methods/*, control_methods/*      embedding.anndata.zarr  (.obsm["X_emb"], one row per cell)
  -> aggregations/*                    aggregated.anndata.zarr (.obsm["X_emb"], one row per sample)
  -> metrics/*                         score.json
```

| step | components |
|---|---|
| data processor | `process_dataset`: the sample of each cell is `--obs_sample` (default `batch`). The label of each sample is `--obs_label`, which must be the same for every cell of a sample. Only with `--random_label`, the samples are instead split at random into two groups (`random_split`), as a placeholder for testing the pipeline; without either, it fails. The technical variables of the samples (`--obs_technical`, default `assay` and `dataset_id`) go into the solution if they can be measured: if at least two values have at least 2 samples each. Other clinical variables are outcomes, `--obs_outcomes` as `name:type[:spec]` (`binary`, `nominal`, `continuous`, `ordinal` with its levels, e.g. `grade:ordinal:G1<G2<G3`, or `survival` with its time and event columns, e.g. `os:survival:os_time,os_event`); `--obs_covariates` (no default) takes columns whose type is found automatically, and `--obs_sex` (default `sex`) is added as a nominal outcome. `--survival_clinical` (no default) lists the clinical variables of a clinical-only survival model. The solution holds two kinds of splits, grouped by donor (`--obs_donor`, default `donor_id`): `--n_split_repeats` (default 8) splits of the donors into halves, stratified by label (`--split_seed`, default 0), for the metrics of ranks and neighbours; and `--n_cv_repeats` (default 3) repeats of 5-fold cross-validation for the probes, grouped by study (`--obs_study`, default `dataset_id`; studies that share a donor are one group), or by donor if fewer than 5 groups have every label. `--obs_replicate_group` (default `donor_id`; for CRC, the donor and time point) groups the samples that `replicate_rank_halves` expects to be near each other, and `--obs_replicate_region` (no default; for CRC, the core or border of the tumor) tells regions apart. `--obs_pair_id` and `--obs_pair_role` (no defaults) pair samples, such as a normal (`reference`) and a tumor (`target`) sample of a donor, for the directional metrics. It records which metrics the dataset has enough donors for (`.uns["applicability"]`; `--ignore_applicability`, default false, runs them all, for tests): 20 donors of each label for the label metrics of the halves, 3 studies with every label and 4 donors for the within-study one, 10 donors of each label in every training fold for the probes, and 20 donors with a value of an outcome (of each value, for a binary or nominal one, whose rarer values are missing; an ordinal level of fewer donors is merged into an adjacent level, and how many donors were affected is recorded in `.uns["outcome_rare_values"]`) and 50 events for survival. The size and label balance of each fold and the adjusted Rand index between the repeats are logged and recorded (`.uns["cv_folds_summary"]`, `.uns["cv_repeat_ari"]`). |
| inputs | Every method embeds the cells of a dataset, and also its pseudobulk (`data_processors/pseudobulk`): one profile per sample, the sum of the counts of its cells, and one profile per cell type in each sample (with at least 10 cells). On the pseudobulk, `pca` is a pseudobulk + PCA baseline; the cell type profiles of a sample are aggregated by their mean and by `cell_type_mean_proportions`. The controls and methods with `info.pseudobulk: false` only embed the cells. `--pseudobulk false` and `--cell_type_pseudobulk false` turn them off. With `--consistency` (default true), `data_processors/perturb_samples` adds perturbed copies of every sample, two halves of its cells stratified by cell type (`<sample>__h1`, `__h2`) and subsamples of 50, 100 and 200 cells (`__sub<n>`); a method's cell embedding is repeated for them (methods do not run again), its pseudobulk inputs are rebuilt from them, and the aggregations run on the samples with their copies, for the consistency metrics only. |
| methods | `pca`: PCA of the normalized expression of the 2000 most highly variable genes. `cell_type_proportions` (baseline): the one-hot cell type of each cell, whose mean is the cell type proportions of a sample. `hvg_expression` (baseline): the normalized expression of the 2000 most highly variable genes; with `mofa`, it is MOFAcell. |
| control methods | `no_information` (negative): the same vector of zeros for every cell. `true_label_embedding` (positive): the one-hot encoding of the label of each cell's sample. `technical_variables` (for batch mixing): the one-hot encoding of the technical variables of each cell's sample; under study-grouped folds, an unseen study is all zeros, so for the probes it only keeps the assay. `clinical_variables`: the other clinical variables of each cell's sample (one-hot or standardized), what they explain of the label. All are only aggregated by the mean. |
| aggregations | `mean`, `max` and `gem` (generalized mean, p = 3, with each dimension shifted to be at least 0): of the embeddings of the cells of each sample, per dimension. `cell_type_mean_proportions`: the mean embedding of each cell type in a sample, then its cell type proportions. `gloscope`: the divergences between the cell distributions of the samples (GloScope R package, on the first 10 principal components of the embedding), placed by multidimensional scaling. `mofa`: the factors of a multicellular factor analysis, with the mean embedding per cell type as views. `abmil` (attention-based multiple instance learning): the cells of a sample pooled with an attention learned from the labels, and `mil_mean`, the same with the mean instead of the attention (`src/utils/mil.py`); trained on one half of the donors of each split to embed the other half, and on the other folds of the cross-validation to predict each fold, with early stopping on a fifth of the training donors (`--max_epochs` 100, `--patience` 10, `--validation_fraction` 0.2), so they are only scored on held-out samples. `cell_type_mean_proportions` declares a block of features per cell type and one for the proportions, and `gloscope` and `mofa` declare their output as coordinates, for the preprocessing of the metrics. A method can limit the aggregations of its embedding with `info.aggregations`. `src/workflows/run_benchmark/aggregation_methods.yaml` (or `--aggregation_methods`) lists the methods an aggregation runs on: `gloscope`, `mofa`, `abmil` and `mil_mean` only on the reference methods `pca`, `hvg_expression`, `scvi`, `scgpt`, `geneformer` and `uce`. |
| metrics | Every metric preprocesses a representation the same way, fitted on what it learns from (the training folds, or the scored half): features that do not vary dropped, z-scored, each declared block of features weighed as one feature, projected on up to 50 principal components (`src/utils/evaluation.py`). Probes, on the cross-validation folds, ranked: `balanced_accuracy` of the label (logistic regression, C chosen by an inner cross-validation; for `abmil` and `mil_mean`, their own predictions), `probe_categorical`, `probe_ordinal` (2 C - 1 with the ordinal C-index), `probe_continuous` (Spearman correlation) and `probe_survival` (Uno's C within study of a Cox model of donors, or its gain over a clinical-only model), each averaged over the outcomes of its type. Ranks and neighbours, in held-out halves of the donors: `map_label_within_study_halves` (ranked), how the samples of other donors of the same study ranked by distance share the label (mAP@R, corrected for chance with shuffles within study, so 0 is chance and 1 perfect); `map_label_halves` (diagnostic), the same over all studies; `map_batch_excess_halves` (ranked, lower is better), the mAP@R of the technical variables beyond shuffles within the label; `knn_covariates_halves` (diagnostic), the outcomes among samples of the same label (mAP@R, or the mean of the 5 nearest for ordinal and continuous ones). Consistency, in held-out halves: `split_half_rank_halves` (ranked), how near the two halves of a sample are among the half-samples of other donors (1 - U / (N - 1), 0.5 is chance); `invariance_cells_halves` (diagnostic), how near a subsample of 100 cells is to its sample; `replicate_rank_halves` (diagnostic), how near two samples of the same donor and label are among samples of the same label of other donors, per kind of pair (same region, core and border, serial, across datasets or assays), with the median distance between partners relative to other donors of the same label. On paired datasets: `direction_coherence` (diagnostic), the cosine similarity of the normal-to-tumor change of donors with the same label minus that of donors with different labels, and `direction_probe` (diagnostic), the balanced accuracy of predicting the label from that change. The 5-nearest-neighbour vote of SPARE (Shitov et al. 2025) is an extra field of every mAP@R metric. `role` in each metric's config says whether it is `ranked` or a `diagnostic`. `scripts/report/paired_comparisons.py` compares each row with a reference row on the same splits (corrected resampled t-test). |

The file formats are in `src/api/file_*.yaml` and the interfaces of the component types
in `src/api/comp_*.yaml`. Aggregations are a component type of their own
(`comp_aggregation.yaml`, namespace `aggregations`), which `run_benchmark` runs on the
output of every method, the way `task_batch_integration` runs `process_integration`.

### How results are reported

The OpenProblems reporting makes one row per method and paramset. Here, a result is a
combination of a method and an aggregation, so `run_benchmark` reports the aggregation as
the paramset: `paramset_name` is the aggregation (`mean`), preceded by the method's own
paramset if it has one (`<paramset>.mean`). A method run on the pseudobulk is reported as
`pseudobulk` instead (`pca` / `pseudobulk`), and a method with a single aggregation in
`info.aggregations`, such as the controls and `cell_type_proportions`, without one.
`runs.yaml` lists only the aggregation runs
(as results) and the metric runs; the method runs are not listed. A method that fails
shows up as failed results, one per aggregation, with the exit code and error of the
method. Use `--store_steps method` to keep the cell embeddings.

## Getting started

```bash
# 1. get the common resources, a submodule
git submodule update --init

# 2. log in to LaminDB (lamin.ai account), and connect once to the instance in .lamin/
uv run --with lamindb==2.12.2 lamin login
uv run --with lamindb==2.12.2 lamin connect openproblems-bio/openproblems-staging

# 2b. download the common test dataset. scripts/sync_resources.sh should do this, but
#     cannot download from LaminDB yet (reported to the maintainers); until then:
uv run --no-project --python 3.12 --with lamindb==2.12.2 python -c "import lamindb as ln, shutil; shutil.copytree(ln.Artifact.get('NcNUHGCs1hm3sYJ70005').cache(), 'resources_test/common/cxg_mouse_pancreas_atlas/dataset.anndata.zarr', dirs_exist_ok=True)"

# 3. create the test resources of this task, from the common test dataset
#    (add --upload to store them in LaminDB, then pin the collection in _viash.yaml)
uv run scripts/create_test_resources/cxg_mouse_pancreas_atlas.py

# 4. test the components, build the containers and run the benchmark on the test data
scripts/project/test_all_components.sh
scripts/project/build_all_docker_containers.sh
scripts/run_benchmark/run_test_local.sh

# 5. on a machine with GPUs, the benchmark on the CRC atlas: set the cpus and memory of the
#    machine in scripts/run_benchmark/labels_vm.config first; `paired` also runs the
#    directional metrics on the tumor and normal pairs
scripts/run_benchmark/run_crc_vm.sh paired
```

## Status

Runs end to end on the common test dataset (checked on 2026-12-08): `viash ns test`
passes for every component, and so do the `process_datasets` and `run_benchmark`
workflows, including the report.

`scripts/sync_resources.sh` cannot download the test resources from LaminDB yet (see
step 2b). On Apple Silicon, set `DOCKER_DEFAULT_PLATFORM=linux/amd64`, as the base images
are amd64 only. With Nextflow 25.10 or later, set `NXF_SYNTAX_PARSER=v1`, as the stricter
config parser rejects the `nextflow.config` that Viash 0.9.7 generates.

The common test dataset has only 3 donors, so 3 samples, and a random placeholder label:
the test scores are noise, and as one label has a single sample, even the controls do
not score 0.5 and 1. On the full Diabetic Kidney Disease dataset (11 donors, label
`disease` or `sex`), `no_information` scores exactly 0.5 and `true_label_embedding` 1. A
small test version of that dataset would let CI check the controls too.

### To do

* Authors, label, summary and description in `_viash.yaml`, and a thumbnail.
* Datasets with a real sample-level label, and the matching `obs_sample`/`obs_label`
  for each of them in `scripts/create_resources/resources.sh`.
* Foundation models as methods: the scFM components of `task_batch_integration`
  (`src/methods/scgpt_zeroshot`, `geneformer`, `uce`, `scprint`, `scimilarity`, `cellplm`)
  read h5ad and write `.obsm["X_emb"]`; here they need to read `dataset.anndata.zarr` and
  write `embedding.anndata.zarr`. They also need `.var["feature_id"]`/`["feature_name"]`,
  which the dataset passes on when the common dataset has them.
