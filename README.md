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
| data processor | `process_dataset`: the sample of each cell is `--obs_sample` (default `batch`). The label of each sample is `--obs_label`, which must be the same for every cell of a sample. Only with `--random_label`, the samples are instead split at random into two groups (`random_split`), as a placeholder for testing the pipeline; without either, it fails. The technical variables of the samples (`--obs_technical`, default `assay` and `dataset_id`) go into the solution if they can be measured: if at least two values have at least 2 samples each. |
| inputs | Every method embeds the cells of a dataset, and also its pseudobulk (`data_processors/pseudobulk`): one profile per sample, the sum of the counts of its cells, and one profile per cell type in each sample (with at least 10 cells). On the pseudobulk, `pca` is a pseudobulk + PCA baseline; the cell type profiles of a sample are aggregated by their mean and by `cell_type_mean_proportions`. The controls and methods with `info.pseudobulk: false` only embed the cells. `--pseudobulk false` and `--cell_type_pseudobulk false` turn them off. |
| methods | `pca`: PCA of the normalized expression of the 2000 most highly variable genes. `cell_type_proportions` (baseline): the one-hot cell type of each cell, whose mean is the cell type proportions of a sample. `hvg_expression` (baseline): the normalized expression of the 2000 most highly variable genes; with `mofa`, it is MOFAcell. |
| control methods | `no_information` (negative): the same vector of zeros for every cell. `true_label_embedding` (positive): the one-hot encoding of the label of each cell's sample. `technical_variables` (for batch mixing): the one-hot encoding of the technical variables of each cell's sample. All are only aggregated by the mean. |
| aggregations | `mean`, `max` and `gem` (generalized mean, p = 3, with each dimension shifted to be at least 0): of the embeddings of the cells of each sample, per dimension. `cell_type_mean_proportions`: the mean embedding of each cell type in a sample, then its cell type proportions. `gloscope`: the divergences between the cell distributions of the samples (GloScope R package, on the first 10 principal components of the embedding), placed by multidimensional scaling. `mofa`: the factors of a multicellular factor analysis, with the mean embedding per cell type as views. `abmil` (attention-based multiple instance learning): the cells of a sample pooled with an attention learned from the labels; trained on one half of the donors of each split and embedding the held-out half, so only the `_halves` metrics are run on it. A method can limit the aggregations of its embedding with `info.aggregations`. `src/workflows/run_benchmark/aggregation_methods.yaml` (or `--aggregation_methods`) lists the methods an aggregation runs on: `gloscope`, `mofa` and `abmil` only on the reference methods `pca`, `hvg_expression`, `scvi`, `scgpt`, `geneformer` and `uce`. |
| metrics | `balanced_accuracy`: balanced accuracy of a logistic regression on the standardized sample representations, in repeated stratified cross-validation grouped by donor. Without information, it scores exactly 1 / number of labels. From SPARE (Shitov et al. 2025): `knn_label`, how well the label of a sample is predicted from its 5 nearest samples of other donors (macro F1, 0 = chance, 1 = perfect), and `knn_batch`, 1 minus the same for its technical variables (1 = well mixed); `knn_batch_excess`, the batch signal beyond what 200 shuffles within each label give. The `_halves` metrics (`balanced_accuracy_halves`, `knn_label_halves`, `knn_batch_halves`, `knn_batch_excess_halves`, `knn_covariates_halves` for other sample-level variables) are computed within held-out halves of the donors (8 × 2 splits in the solution) and averaged, so that they compare with `abmil`. Batch metrics only run on datasets with technical variables that can be measured, `knn_covariates_halves` on datasets with covariates. |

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
