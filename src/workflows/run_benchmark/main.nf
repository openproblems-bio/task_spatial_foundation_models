include { checkItemAllowed; paramsetsFromVariants; expandParamsets; methodMatchesParamset; checkMethodAllowed; readTaskResources; readTaskAttempts; laminUri } from "${meta.resources_dir}/helper.nf"

workflow auto {
  findStates(params, meta.config)
    | meta.workflow.run(
      auto: [publish: "state"]
    )
}

// construct list of methods and control methods
methods = [
  no_information,
  true_label_embedding,
  technical_variables,
  clinical_variables,
  pca,
  cell_type_proportions,
  hvg_expression,
  scvi,
  // foundation models; the ones without a model file download their weights
  geneformer,
  scgpt,
  scconcept,
  state,
  transcriptformer,
  aido_cell,
  scprint2,
  scgpt_spatial,
  genept,
  scvi_census,
  nicheformer,
  sccello,
  teddy,
  stack,
  bmfm_rna,
  c2s_scale,
  cellplm.run(
    args: [model: file("s3://openproblems-work/cache/cellplm-ckpt.zip")]
  ),
  scimilarity.run(
    args: [model: file("s3://openproblems-work/cache/scimilarity-model_v1.1.tar.gz")]
  ),
  uce.run(
    args: [model: file("s3://openproblems-work/cache/uce-model-v5.zip")]
  )
]

// construct list of aggregations, each of which is run on the output of every method
aggregations = [
  mean,
  max,
  gem,
  cell_type_mean_proportions,
  gloscope,
  mofa,
  abmil,
  mil_mean,
  // only applies to the uce method
  pulsar
]

// construct list of metrics. the probes are scored on the cross-validation folds of the
// solution, and the scores of ranks and neighbours on its held-out halves
metrics = [
  balanced_accuracy,
  probe_categorical,
  probe_ordinal,
  probe_continuous,
  probe_survival,
  map_label_within_study_halves,
  map_label_halves,
  map_batch_excess_halves,
  knn_covariates_halves,
  replicate_rank_halves,
  permanova,
  // on datasets of paired samples only
  direction_coherence,
  direction_probe,
  // on the samples and their perturbed copies only
  split_half_rank_halves,
  invariance_cells_halves
]

// the file names of the outputs that can be stored with --store_steps
store_filenames = [
  method: "embedding.anndata.zarr",
  aggregation: "aggregated.anndata.zarr",
  metric: "score.json"
]

// which methods are run on a dataset: only on the normalisation the component
// is asking for, only for its own paramsets, and only if allowed by
// --methods_include/--methods_exclude
method_filter = { id, state, comp ->
  def norm = state.dataset_uns.normalization_id
  def pref = comp.config.info.preferred_normalization
  // if the preferred normalisation is none at all,
  // we can pass whichever dataset we want
  def norm_check = (norm == "log_cp10k" && pref == "counts") || norm == pref
  def paramset_check = methodMatchesParamset(state, comp.config.name)
  def method_check = checkMethodAllowed(
    comp.config.name,
    state.paramset_name,
    state.methods_include,
    state.methods_exclude
  )
  // the pseudobulk inputs are for methods only, not for the controls, and not for
  // methods that opt out with `info.pseudobulk: false`
  def input_check = state.input_type == "cells" ||
    (comp.config.info.type == "method" && comp.config.info.pseudobulk != false)

  norm_check && paramset_check && method_check && input_check
}

// the aggregations run on the inputs other than the cells. on the pseudobulk,
// each sample is a single profile: the mean (max, gem and the like would give
// the same vector), and model-based aggregations, which still transform it,
// e.g. pulsar on the UCE embedding of the pseudobulk. on the cell type
// pseudobulk, each sample is one profile per cell type: their mean, and their
// embeddings side by side with the cell type proportions; GloScope and MOFA need
// the cells of a sample
input_aggregations = [
  pseudobulk: ["mean", "pulsar"],
  cell_type_pseudobulk: ["mean", "cell_type_mean_proportions"]
]

// which aggregations are run on a cell embedding: the ones the user asked for,
// skipping method-specific ones on other methods
aggregation_filter = { id, state, comp ->
  // on a pseudobulk input, only some aggregations make sense: see input_aggregations
  def input_check = state.input_type == "cells" || comp.config.name in input_aggregations[state.input_type]
  // the perturbed copies of the samples are only for the consistency metrics, which
  // aggregations that learn from the labels do not support yet
  def perturbed_check = !state.perturbed || !comp.config.info.supervised
  // a method can list the aggregations that make sense for its embedding, in
  // `info.aggregations`
  def method_check = !state.method_aggregations || comp.config.name in state.method_aggregations
  // the only methods an aggregation can take, if it lists them in `info.methods`,
  // e.g. pulsar only takes uce
  def capability_check = !comp.config.info.methods || state.method_id in comp.config.info.methods
  // the methods an aggregation runs on, if it is listed in aggregation_methods.yaml
  // or --aggregation_methods: e.g. only reference methods for an expensive one
  def listed_methods = state.aggregation_methods_map[comp.config.name]
  def combination_check = listed_methods == null || state.method_id in listed_methods
  def allowed = checkItemAllowed(
    comp.config.name,
    state.aggregations_include,
    state.aggregations_exclude,
    "aggregations_include",
    "aggregations_exclude"
  )

  input_check && perturbed_check && method_check && capability_check && combination_check && allowed
}

// which metrics are run on a sample representation: the ones the user asked for, and
// only on datasets with what they need (`info.requires_*`): the halves of the samples,
// their cross-validation folds, technical variables that can be measured, or outcomes
// of one of the types listed. an aggregation that learns from the labels
// (`info.supervised`), such as AB-MIL, only has held-out representations and
// predictions, which only some metrics use (`info.supports_supervised`). a metric for
// which the dataset has too few donors exits with code 99 (not applicable)
metric_filter = { id, state, comp ->
  def info = comp.config.info
  def outcome_types = state.dataset_uns.outcome_types ?: []
  def requirements_check =
    (!info.requires_splits || state.dataset_uns.split_repeats) &&
    (!info.requires_cv || state.dataset_uns.cv_repeats) &&
    (!info.requires_technical_covariates || state.dataset_uns.technical_covariates) &&
    (!info.requires_outcomes || info.requires_outcomes.any{ it in outcome_types }) &&
    (!info.requires_pairs || state.dataset_uns.paired)
  def supervised_check = !state.aggregation_supervised || info.supports_supervised
  // the consistency metrics (`info.requires_perturbed`) only run on the samples with
  // their perturbed copies, and the other metrics only on the samples
  def perturbed_check = (info.requires_perturbed ?: false) == (state.perturbed ?: false)
  def allowed = checkItemAllowed(
    comp.config.name,
    state.metrics_include,
    state.metrics_exclude,
    "metrics_include",
    "metrics_exclude"
  )

  requirements_check && supervised_check && perturbed_check && allowed
}

// the id of a run is the chain of steps that led to it:
// <dataset_id>/<method_id>/<paramset_name>[/<input>][/perturbed]/<aggregation_id>/<metric_id>,
// where <input> is `pseudobulk` or `cell_type_pseudobulk` if the method did not
// embed the cells, and `perturbed` marks the samples with their perturbed copies
method_run_id = { id, state, comp ->
  id + "/" + comp.config.name + "/" + (state.paramset_name ?: "default") +
    (state.input_type == "cells" ? "" : "/" + state.input_type) +
    (state.perturbed ? "/perturbed" : "")
}
aggregation_run_id = { id, state, comp ->
  id + "/" + comp.config.name
}
metric_run_id = { id, state, comp ->
  id + "/" + comp.config.name
}

// a result is one combination of a method and an aggregation. the reporting
// makes one row per method and paramset, so the aggregation is reported as the
// paramset of the result: its name, preceded by the name of the method's
// paramset if it has one, and its id added to the method's paramset arguments.
// a method run on the pseudobulk input is reported as `pseudobulk` instead, as
// the mean of the single profile of each sample is that profile; another
// aggregation of it, such as pulsar, as `pseudobulk.<aggregation>`. on the cell
// type pseudobulk, as `cell_type_pseudobulk.<aggregation>`. a method with a
// single aggregation in `info.aggregations`, such as a control or a baseline, is
// reported without it, as it has no choice of aggregation.
boolean hasSingleAggregation(String inputType, List methodAggregations) {
  inputType == "cells" && methodAggregations?.size() == 1
}
String resultParamsetName(String methodParamsetName, String aggregationId, String inputType, List methodAggregations) {
  if (hasSingleAggregation(inputType, methodAggregations)) {
    return methodParamsetName
  }
  def name = inputType == "cells" ? aggregationId :
    inputType == "pseudobulk" && aggregationId == "mean" ? "pseudobulk" : inputType + "." + aggregationId
  methodParamsetName ? methodParamsetName + "." + name : name
}
Map resultParamset(Map methodParamset, String aggregationId, String inputType, List methodAggregations) {
  if (hasSingleAggregation(inputType, methodAggregations)) {
    return methodParamset
  }
  def paramset = (methodParamset ?: [:]) + [aggregation: aggregationId]
  inputType == "cells" ? paramset : paramset + [input: inputType]
}

// the runs of a step that will be attempted: one per component that passes the
// filter. what a run is, is recorded here rather than derived from its id. the
// uids tell which version of the dataset and of the component a run used, so a
// later benchmark can tell whether it would be any different.
//
// only the runs of the aggregations and the metrics are recorded: an aggregation
// run is a result, and its metric runs point to it. the runs of the methods are
// not recorded, as the reporting would list each of them as a result without
// scores. instead, the aggregation runs are planned before the methods run, so
// that a method that failed shows up as failed aggregation runs.
def attemptedRuns(ch, String step, List components, Closure filter, Closure run_id) {
  ch.flatMap{ id, state ->
    def component_uids = state.component_uids ? readYaml(state.component_uids) : [:]
    components
      .findAll{ comp -> filter(id, state, comp) }
      .collect{ comp ->
        def new_id = run_id(id, state, comp)
        def aggregation_id = step == "aggregation" ? comp.config.name : state.aggregation_id
        def run = [
          run_id: new_id,
          // the run of which this run used the output; for the samples with their
          // perturbed copies, the result of the samples
          parent_run_id: step == "metric" ? (state.result_run_id ?: id) : null,
          // the run of the method whose cell embedding this run used
          method_run_id: step == "aggregation" ? id : state.method_run_id,
          step: step,
          dataset_id: state.dataset_uns.dataset_id,
          normalization_id: state.dataset_uns.normalization_id,
          method_id: state.method_id,
          aggregation_id: aggregation_id,
          // what the method embedded: `cells`, `pseudobulk` (one profile per sample)
          // or `cell_type_pseudobulk` (one profile per cell type in each sample)
          input: state.input_type,
          paramset_name: resultParamsetName(state.paramset_name, aggregation_id, state.input_type, state.method_aggregations),
          paramset: resultParamset(state.paramset, aggregation_id, state.input_type, state.method_aggregations),
          method_paramset_name: state.paramset_name,
          metric_component: step == "metric" ? comp.config.name : null,
          component_uid: component_uids[comp.config.namespace + "/" + comp.config.name],
          dataset_artifacts: [
            dataset: laminUri(state.input_dataset),
            solution: laminUri(state.input_solution)
          ]
        ]
        [new_id, [run: run]]
      }
  }
}

// the runs of a step that finished, with the resources they used, and for a
// metric, its scores. if the step is listed in --store_steps, the output of a
// run is published at its id, so next to the outputs of the steps it was
// derived from.
def finishedRuns(ch, String step) {
  ch.map{ id, state ->
    def output_file = state[step + "_output"]
    def run = [run_id: id, resources: readTaskResources(output_file)]
    if (state.score_uns) {
      run += state.score_uns.subMap(["metric_ids", "metric_values"])
    }
    if (step in (state.store_steps ?: [])) {
      run.output = id + "/" + store_filenames[step]
    }
    [id, [run: run, output_file: output_file]]
  }
}

workflow run_wf {
  take:
  input_ch

  main:

  /****************************
   * EXTRACT DATASET METADATA *
   ****************************/
  dataset_ch = input_ch
    // store join id, and the methods each aggregation runs on
    | map{ id, state ->
      def aggregation_methods = state.aggregation_methods ?: meta.resources_dir.resolve("aggregation_methods.yaml")
      [id, state + ["_meta": [join_id: id], aggregation_methods_map: readYaml(aggregation_methods) ?: [:]]]
    }

    // extract the dataset metadata
    | extract_uns_metadata.run(
      fromState: [input: "input_solution"],
      toState: { id, output, state ->
        state + [
          dataset_uns: readYaml(output.output).uns
        ]
      }
    )

  /*********************************************
   * RUN METHODS, AGGREGATIONS AND METRICS     *
   *********************************************/
  paramset_ch = dataset_ch

    // make the pseudobulk version of the dataset: one profile per sample
    | pseudobulk.run(
      runIf: { id, state -> state.pseudobulk },
      fromState: [input: "input_dataset"],
      toState: [pseudobulk_dataset: "output"]
    )

    // and one per cell type in each sample
    | pseudobulk.run(
      key: "pseudobulk_by_cell_type",
      runIf: { id, state -> state.cell_type_pseudobulk },
      fromState: { id, state -> [input: state.input_dataset, by_cell_type: true] },
      toState: [cell_type_pseudobulk_dataset: "output"]
    )

    // the samples with perturbed copies of them (halves and subsamples of their cells),
    // for the consistency metrics, and the pseudobulk of those. on the cells, a method's
    // embedding is repeated for the copies below, so that it never runs again for them
    | perturb_samples.run(
      key: "perturb_dataset",
      runIf: { id, state -> state.consistency },
      fromState: [input: "input_dataset"],
      toState: [perturbed_dataset: "output"]
    )
    | pseudobulk.run(
      key: "pseudobulk_perturbed",
      runIf: { id, state -> state.consistency && state.pseudobulk },
      fromState: [input: "perturbed_dataset"],
      toState: [pseudobulk_perturbed_dataset: "output"]
    )
    | pseudobulk.run(
      key: "pseudobulk_by_cell_type_perturbed",
      runIf: { id, state -> state.consistency && state.cell_type_pseudobulk },
      fromState: { id, state -> [input: state.perturbed_dataset, by_cell_type: true] },
      toState: [cell_type_pseudobulk_perturbed_dataset: "output"]
    )

    // expand the channel so parameterised methods run once per paramset.
    // the paramsets are read from the --paramsets file if provided, and
    // default to the method components' info.variants.
    | flatMap { id, state ->
      def method_paramsets = state.paramsets
        ? readYaml(state.paramsets)
        : paramsetsFromVariants(methods)
      expandParamsets(id, state, method_paramsets)
    }

    // and once per input: the cells of the dataset, its pseudobulk, and its
    // pseudobulk per cell type
    | flatMap { id, state ->
      def inputs = [[input_type: "cells", method_input: state.input_dataset]]
      if (state.pseudobulk_dataset) {
        inputs << [input_type: "pseudobulk", method_input: state.pseudobulk_dataset]
      }
      if (state.cell_type_pseudobulk_dataset) {
        inputs << [input_type: "cell_type_pseudobulk", method_input: state.cell_type_pseudobulk_dataset]
      }
      // the pseudobulk of the perturbed copies, embedded by the methods (cheap: one
      // profile per copy, or per cell type in each copy)
      if (state.pseudobulk_perturbed_dataset) {
        inputs << [input_type: "pseudobulk", perturbed: true, method_input: state.pseudobulk_perturbed_dataset]
      }
      if (state.cell_type_pseudobulk_perturbed_dataset) {
        inputs << [input_type: "cell_type_pseudobulk", perturbed: true, method_input: state.cell_type_pseudobulk_perturbed_dataset]
      }
      inputs.collect{ input -> [id, state + input] }
    }

  method_ch = paramset_ch

    // run all methods: each embeds the cells of the dataset, or the profiles of
    // its pseudobulk
    | runEach(
      components: methods,
      filter: method_filter,
      id: method_run_id,

      // use 'fromState' to fetch the arguments the component requires from the overall state,
      // along with the paramset arguments (if any)
      fromState: { id, state, comp ->
        def new_args = [
          input: state.method_input
        ]
        if (comp.config.info.type == "control_method") {
          new_args.input_solution = state.input_solution
        }
        new_args + (state.paramset ?: [:])
      },

      // use 'toState' to publish that component's outputs to the overall state
      toState: { id, output, state, comp ->
        state + [
          method_id: comp.config.name,
          method_run_id: id,
          method_output: output.output,
          method_aggregations: comp.config.info.aggregations
        ]
      }
    )

  // the cell embedding of each method repeated for the perturbed copies of the samples
  perturbed_method_ch = method_ch
    | filter{ id, state -> state.input_type == "cells" && !state.perturbed && state.perturbed_dataset }
    | map{ id, state -> [id + "/perturbed", state + [perturbed: true]] }
    | perturb_samples.run(
      key: "perturb_embedding",
      fromState: { id, state -> [input: state.perturbed_dataset, input_embedding: state.method_output] },
      toState: { id, output, state ->
        state + [method_input: state.perturbed_dataset, method_output: output.output_embedding]
      }
    )

  aggregation_ch = method_ch
    | mix(perturbed_method_ch)

    // run all aggregations on the cell embedding of each method: each makes one
    // vector per sample
    | runEach(
      components: aggregations,
      filter: aggregation_filter,
      id: aggregation_run_id,

      // an aggregation that learns from the labels (`info.supervised`), such as
      // AB-MIL, also gets the solution
      fromState: { id, state, comp ->
        def new_args = [
          input_dataset: state.method_input,
          input_embedding: state.method_output
        ]
        if (comp.config.info.supervised) {
          new_args.input_solution = state.input_solution
        }
        new_args
      },
      toState: { id, output, state, comp ->
        state + [
          aggregation_id: comp.config.name,
          aggregation_supervised: comp.config.info.supervised ?: false,
          aggregation_run_id: id,
          // the result the scores belong to: for the perturbed copies, that of the samples
          result_run_id: id.replace("/perturbed", ""),
          aggregation_output: output.output
        ]
      }
    )

  metric_ch = aggregation_ch

    // run all metrics on each sample representation
    | runEach(
      components: metrics,
      filter: metric_filter,
      id: metric_run_id,

      fromState: [
        input_solution: "input_solution",
        input_aggregated: "aggregation_output"
      ],
      toState: { id, output, state, comp ->
        state + [
          metric_id: comp.config.name,
          metric_output: output.output
        ]
      }
    )

  // read the scores, tagged with the paramset of the result (see
  // resultParamsetName) and with the id of the aggregation run they belong to,
  // so their resource usage can be found in the trace
  scored_ch = metric_ch
    | map{ id, state ->
      def score_uns = readJson(state.metric_output) + [
        paramset_name: resultParamsetName(state.paramset_name, state.aggregation_id, state.input_type, state.method_aggregations),
        paramset: resultParamset(state.paramset, state.aggregation_id, state.input_type, state.method_aggregations),
        metric_component: state.metric_id,
        metric_run_id: id,
        run_ids: [state.result_run_id]
      ]
      [id, state + [score_uns: score_uns]]
    }

  score_ch = scored_ch
    | joinStates { ids, states ->
      ["output", [score_uns: states.collect{it.score_uns}]]
    }

  /*******************
   * RECORD THE RUNS *
   *******************/
  // the method runs that will be attempted, known before they run, so that the
  // aggregation runs of a method that fails are attempted, and so recorded as failed
  planned_method_ch = paramset_ch
    // the perturbed copies are not results of their own
    | filter{ id, state -> !state.perturbed }
    | flatMap{ id, state ->
      methods
        .findAll{ comp -> method_filter(id, state, comp) }
        .collect{ comp ->
          def new_id = method_run_id(id, state, comp)
          [new_id, state + [
            method_id: comp.config.name,
            method_run_id: new_id,
            method_aggregations: comp.config.info.aggregations
          ]]
        }
    }

  attempted_ch = attemptedRuns(planned_method_ch, "aggregation", aggregations, aggregation_filter, aggregation_run_id)
    | mix(attemptedRuns(aggregation_ch, "metric", metrics, metric_filter, metric_run_id))
    | joinStates { ids, states ->
      ["output", [attempted_runs: states.collect{it.run}]]
    }

  finished_ch = finishedRuns(aggregation_ch | filter{ id, state -> !state.perturbed }, "aggregation")
    | mix(finishedRuns(scored_ch, "metric"))

  // the cell embeddings, if --store_steps includes method. the runs of the
  // methods are not recorded, so their outputs are published here directly.
  method_stored_ch = method_ch
    | filter{ id, state -> "method" in (state.store_steps ?: []) }
    | map{ id, state ->
      ["store:" + id, [state.method_output], [id + "/" + store_filenames.method]]
    }

  // the outputs of the steps listed in --store_steps, published below. the
  // process that does so gets its own tag, so its trace is not mistaken for
  // that of the run
  stored_files_ch = finished_ch
    | filter{ id, state -> state.run.output }
    | map{ id, state -> ["store:" + id, [state.output_file], [state.run.output]] }
    | mix(method_stored_ch)

  finished_runs_ch = finished_ch
    | joinStates { ids, states ->
      ["output", [finished_runs: states.collect{it.run}]]
    }

  /*******************
   * GATHER METADATA *
   *******************/
  meta_ch = dataset_ch
    // only keep one of the normalization methods
    | filter{ id, state ->
      state.dataset_uns.normalization_id == "log_cp10k"
    }
    | joinStates { ids, states ->
      // gather the dataset metadata, without the normalization id
      def dataset_uns = states.collect{state ->
        def uns = state.dataset_uns.clone()
        uns.remove("normalization_id")
        uns
      }

      // gather the task info and annotate it with the commit and timestamp
      def task_info = readYaml(meta.resources_dir.resolve("_viash.yaml"))
      // commitId is null when nextflow runs from a local checkout instead of a revision
      if (workflow.commitId) {
        task_info.commit = workflow.commitId
      }
      // the launch time -- workflow.complete is only known once the run is over
      task_info.timestamp = workflow.start.toInstant()
        .truncatedTo(java.time.temporal.ChronoUnit.SECONDS).toString()

      def new_state = [
        dataset_uns: dataset_uns,
        task_info: task_info,
        _meta: states[0]._meta
      ]

      ["output", new_state]
    }

  /*********************
   * WRITE THE RESULTS *
   *********************/
  output_ch = score_ch
    | mix(meta_ch, attempted_ch, finished_runs_ch)
    | joinStates{ ids, states ->
      def merged = states.inject([:]) { acc, m -> acc + m }

      // a run that was attempted but did not finish, failed
      def attempted_runs = merged.attempted_runs ?: []
      def finished_runs = (merged.finished_runs ?: []).collectEntries{ [it.run_id, it] }

      // how each attempt at a run ended, as listed in the trace file of nextflow:
      // the exit code, the work directory, and for a failed run, the resources it
      // used and the last lines of its stderr. empty if the trace is not enabled.
      def attempts = readTaskAttempts(
        (attempted_runs.collect{ it.run_id } + attempted_runs.collect{ it.method_run_id }).unique()
      )

      def runs = attempted_runs.collect{ run ->
        def finished = finished_runs[run.run_id]
        def run_attempts = attempts[run.run_id] ?: []
        if (!run_attempts && !finished && run.step == "aggregation") {
          // the method failed, so the aggregation never ran: report how the method ended
          run_attempts = attempts[run.method_run_id] ?: []
        }
        def last_attempt = run_attempts ? run_attempts.last() : [:]
        def record = run + [status: finished ? "succeeded" : "failed"]
        if (last_attempt.exit_code != null) {
          // 0: succeeded, 99: not applicable to this dataset,
          // 130-145: killed, usually for using too much memory or time
          record.exit_code = last_attempt.exit_code
        }
        record += finished ?: last_attempt.subMap(["resources", "error"])
        if (run_attempts.size() > 1) {
          // the attempts before the last one, e.g. when a run was retried with more memory
          record.previous_attempts = run_attempts.init().collect{
            it.subMap(["exit_code", "resources", "error", "work_dir"])
          }
        }
        if (last_attempt.work_dir) {
          record.work_dir = last_attempt.work_dir
        }
        record
      }

      // store the scores, runs, dataset metadata, component configs and task info in one directory
      def results = [
        "score_uns.yaml": merged.score_uns,
        "runs.yaml": runs,
        "dataset_uns.yaml": merged.dataset_uns,
        "method_configs.yaml": methods.collect{it.config},
        "aggregation_configs.yaml": aggregations.collect{it.config},
        "metric_configs.yaml": metrics.collect{it.config},
        "task_info.yaml": merged.task_info
      ]
      def results_dir = tempDir("results")
      results.each{ filename, data ->
        results_dir.resolve(filename).write(toYamlBlob(data))
      }

      [ids[0], [output_results: results_dir, _meta: merged._meta]]
    }

  /*****************
   * REPORT ON RUN *
   *****************/
  // process the results as for the website, to review the quality control of
  // this run. a failure in these steps is ignored (see the labels configs in
  // common/nextflow_helpers), and the report is published on its own, so it
  // never holds up the results.
  report_files_ch = output_ch
    | process_task_results.run(
      fromState: { id, state ->
        def results_dir = state.output_results
        [
          input_task_info: results_dir.resolve("task_info.yaml"),
          input_dataset_info: results_dir.resolve("dataset_uns.yaml"),
          input_method_configs: results_dir.resolve("method_configs.yaml"),
          input_metric_configs: results_dir.resolve("metric_configs.yaml"),
          input_scores: results_dir.resolve("score_uns.yaml"),
          input_runs: results_dir.resolve("runs.yaml")
        ]
      },
      toState: { id, output, state -> output }
    )
    | map { id, state ->
      def files = [
        output_combined: "task_results.json",
        output_report: "report.html",
        output_quality_control: "quality_control.json",
        output_results: "results.json",
        output_task_info: "task_info.json",
        output_dataset_info: "dataset_info.json",
        output_method_info: "method_info.json",
        output_metric_info: "metric_info.json"
      ].findAll { key, name -> state[key] }
      ["report", files.collect{ key, name -> state[key] }, files.collect{ key, name -> "report/" + name }]
    }

  /***********************
   * PUBLISH OTHER FILES *
   ***********************/
  stored_files_ch
    | mix(report_files_ch)
    | publishFilesProc

  emit:
  output_ch
}
