include { findArgumentSchema } from "${meta.resources_dir}/helper.nf"

workflow auto {
  findStates(params, meta.config)
    | meta.workflow.run(
      auto: [publish: "state"]
    )
}

workflow run_wf {
  take:
  input_ch

  main:
  output_ch = input_ch

    | check_dataset_with_schema.run(
      fromState: { id, state ->
        def schema = findArgumentSchema(meta.config, "input")
        def schemaYaml = tempFile("schema.yaml")
        writeYaml(schema, schemaYaml)
        [
          "input": state.input,
          "schema": schemaYaml
        ]
      },
      toState: { id, output, state ->
        // read the output to see if dataset passed the qc
        def checks = readYaml(output.output)
        state + [
          "dataset": checks["exit_code"] == 0 ? state.input : null,
        ]
      }
    )

    // remove datasets which didn't pass the schema check
    | filter { id, state ->
      state.dataset != null
    }

    | process_dataset.run(
      fromState: [
        input: "dataset",
        obs_sample: "obs_sample",
        obs_label: "obs_label",
        random_label: "random_label",
        obs_technical: "obs_technical",
        obs_donor: "obs_donor",
        obs_covariates: "obs_covariates",
        obs_outcomes: "obs_outcomes",
        obs_sex: "obs_sex",
        survival_clinical: "survival_clinical",
        obs_study: "obs_study",
        obs_replicate_group: "obs_replicate_group",
        obs_replicate_region: "obs_replicate_region",
        obs_pair_id: "obs_pair_id",
        obs_pair_role: "obs_pair_role",
        ignore_applicability: "ignore_applicability"
      ],
      toState: [
        output_dataset: "output_dataset",
        output_solution: "output_solution"
      ]
    )

    // only output the files for which an output file was specified
    | setState(["output_dataset", "output_solution"])

  emit:
  output_ch
}
