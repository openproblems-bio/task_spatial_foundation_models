import sys

## VIASH START
par = {
  "input_dataset": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/dataset.anndata.zarr",
  "input_embedding": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/embedding.anndata.zarr",
  "input_solution": "resources_test/task_spatial_foundation_models/cxg_mouse_pancreas_atlas/solution.anndata.zarr",
  "output": "output.anndata.zarr",
  "max_epochs": 100,
  "patience": 10,
  "validation_fraction": 0.2,
  "max_cells": 1000,
  "hidden_dim": 128,
  "learning_rate": 0.0005,
  "weight_decay": 0.0001,
  "seed": 0,
}
meta = {
  "name": "abmil",
  "resources_dir": "src/utils",
}
## VIASH END

sys.path.append(meta["resources_dir"])
import mil

mil.run(par, meta, pooling="attention")
