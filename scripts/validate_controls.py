#!/usr/bin/env python3
"""
Validation script for task_spatial_foundation_models control methods.

Checks that each control method's output zarr is well-formed:
  - .obsm["X_emb"] exists and has the right shape (n_obs, n_dims)
  - .uns contains the required keys: dataset_id, normalization_id, method_id
  - Embedding values are finite (no NaN/Inf)
  - Embedding variance is as expected (zero for no_information, non-zero for others)

Usage:
  python scripts/validate_controls.py --input_dir <path_to_dataset_zarr> --output_dir <path_to_outputs>

If --output_dir is omitted, runs each control method first using viash,
then validates the outputs.
"""

import argparse
import sys
import os
import subprocess

import anndata as ad
import numpy as np


# ── Control methods and their expected properties ────────────────────────
CONTROLS = {
    "no_information": {
        "expect_zero_variance": True,
        "description": "All-zeros embedding (negative control)",
    },
    "true_label_embedding": {
        "expect_zero_variance": False,
        "description": "One-hot label encoding (positive control)",
    },
    "technical_variables": {
        "expect_zero_variance": False,
        "description": "One-hot technical variables",
    },
    "clinical_variables": {
        "expect_zero_variance": False,
        "description": "Encoded clinical outcomes",
    },
    "random_embedding": {
        "expect_zero_variance": False,
        "description": "Random normal vectors (negative control with variance)",
    },
}

REQUIRED_UNS_KEYS = ["dataset_id", "normalization_id", "method_id"]


def validate_output(zarr_path: str, method_name: str, n_obs_expected: int | None = None) -> list[str]:
    """Validate a single control method output. Returns list of error messages (empty = pass)."""
    errors = []

    # ── 1. File exists and is readable ───────────────────────────────
    if not os.path.exists(zarr_path):
        return [f"Output file not found: {zarr_path}"]

    try:
        adata = ad.read_zarr(zarr_path)
    except Exception as e:
        return [f"Failed to read zarr: {e}"]

    # ── 2. .obsm["X_emb"] exists ─────────────────────────────────────
    if "X_emb" not in adata.obsm:
        errors.append("Missing .obsm['X_emb']")
        return errors  # can't do further checks without the embedding

    emb = adata.obsm["X_emb"]

    # ── 3. Shape checks ──────────────────────────────────────────────
    if emb.ndim != 2:
        errors.append(f".obsm['X_emb'] has {emb.ndim} dimensions, expected 2")
    elif emb.shape[0] == 0:
        errors.append(".obsm['X_emb'] has 0 rows")
    elif emb.shape[1] == 0:
        errors.append(".obsm['X_emb'] has 0 columns")

    if n_obs_expected is not None and emb.shape[0] != n_obs_expected:
        errors.append(
            f"Row count mismatch: embedding has {emb.shape[0]} rows, "
            f"dataset has {n_obs_expected} cells"
        )

    # ── 4. Finite values ─────────────────────────────────────────────
    emb_array = np.asarray(emb)
    if not np.isfinite(emb_array).all():
        n_nan = np.isnan(emb_array).sum()
        n_inf = np.isinf(emb_array).sum()
        errors.append(f"Non-finite values: {n_nan} NaN, {n_inf} Inf")

    # ── 5. Variance check ────────────────────────────────────────────
    props = CONTROLS.get(method_name, {})
    if props.get("expect_zero_variance", False):
        col_var = emb_array.var(axis=0)
        if col_var.max() > 1e-10:
            errors.append(
                f"Expected zero variance (negative control) but max column "
                f"variance = {col_var.max():.6e}"
            )
    else:
        col_var = emb_array.var(axis=0)
        if col_var.max() < 1e-10:
            errors.append(
                f"Expected non-zero variance but max column variance = "
                f"{col_var.max():.6e} — embedding may be degenerate"
            )

    # ── 6. Required .uns keys ────────────────────────────────────────
    for key in REQUIRED_UNS_KEYS:
        if key not in adata.uns:
            errors.append(f"Missing .uns['{key}']")

    # ── 7. method_id matches ─────────────────────────────────────────
    if "method_id" in adata.uns and adata.uns["method_id"] != method_name:
        errors.append(
            f".uns['method_id'] = '{adata.uns['method_id']}', "
            f"expected '{method_name}'"
        )

    return errors


def main():
    parser = argparse.ArgumentParser(description="Validate control method outputs")
    parser.add_argument(
        "--input_dir",
        type=str,
        default=None,
        help="Path to the dataset.anndata.zarr (to get expected n_obs)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory containing control method output zarrs (each in a subfolder named by method)",
    )
    parser.add_argument(
        "--methods",
        type=str,
        nargs="*",
        default=None,
        help="Specific methods to validate (default: all known controls)",
    )
    args = parser.parse_args()

    # Read expected cell count from input dataset
    n_obs_expected = None
    if args.input_dir and os.path.exists(args.input_dir):
        try:
            ds = ad.read_zarr(args.input_dir)
            n_obs_expected = ds.n_obs
            print(f"Dataset: {n_obs_expected} cells\n")
        except Exception as e:
            print(f"Warning: could not read input dataset: {e}\n")

    methods_to_check = args.methods if args.methods else list(CONTROLS.keys())

    # ── Run validation ───────────────────────────────────────────────
    results = {}
    for method in methods_to_check:
        # Try two common output path patterns
        zarr_path = os.path.join(args.output_dir, method, "embedding.anndata.zarr")
        if not os.path.exists(zarr_path):
            zarr_path = os.path.join(args.output_dir, method, "output.anndata.zarr")
        if not os.path.exists(zarr_path):
            zarr_path = os.path.join(args.output_dir, f"{method}.anndata.zarr")

        desc = CONTROLS.get(method, {}).get("description", "")
        print(f"{'─' * 60}")
        print(f"  {method}")
        if desc:
            print(f"  {desc}")
        print(f"  path: {zarr_path}")

        errors = validate_output(zarr_path, method, n_obs_expected)
        results[method] = errors

        if errors:
            print(f"  ❌ FAIL")
            for err in errors:
                print(f"     • {err}")
        else:
            # Read to show shape
            try:
                adata = ad.read_zarr(zarr_path)
                shape = adata.obsm["X_emb"].shape
                print(f"  ✅ PASS  ({shape[0]} cells × {shape[1]} dims)")
            except Exception:
                print(f"  ✅ PASS")
        print()

    # ── Summary ──────────────────────────────────────────────────────
    print(f"{'═' * 60}")
    n_pass = sum(1 for e in results.values() if not e)
    n_fail = sum(1 for e in results.values() if e)
    n_skip = len(methods_to_check) - len(results)

    print(f"  TOTAL: {n_pass} passed, {n_fail} failed, {n_skip} skipped")
    print(f"{'═' * 60}")

    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
