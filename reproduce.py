"""Reproduce the reported results and smoke-test the exhaustive searches."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
from pandas.testing import assert_frame_equal


ROOT = Path(__file__).resolve().parent


def same_csv(actual, expected):
    assert_frame_equal(pd.read_csv(actual), pd.read_csv(expected), check_exact=False, rtol=0, atol=1e-10)


def reproduce(output):
    output.mkdir(parents=True, exist_ok=False)
    env = os.environ | {
        "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(output / ".matplotlib"),
        "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
    }

    def run(name, script, *args):
        log = output / f"{name}.log"
        with log.open("w") as stream:
            process = subprocess.run(
                [sys.executable, "-B", str(ROOT / "scripts" / script), *map(str, args)],
                cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
            )
        if process.returncode:
            raise RuntimeError(f"{name} failed. See {log}")
        print(f"Finished {name}.", flush=True)

    plan = ROOT / "final-evaluation-plan.json"
    config = json.loads(plan.read_text())
    data, groups, frontier = (ROOT / config[key] for key in ("data", "predictor_mapping", "validation_frontier"))
    results = ROOT / "results"

    run("model-comparison", "run_2024_ces.py", data, groups)
    run("final-evaluation", "run_final_evaluation.py", plan, "--output-dir", output / "final-evaluation")
    (output / "bootstrap-validation").mkdir()
    run("bootstrap", "run_budget_bootstrap.py", plan, output / "bootstrap-validation/paired-bootstrap.csv")
    run("prices", "run_price_sensitivity.py", data, groups,
        "--scores", results / "sensitivity-budget-7/subset-scores.csv",
        "--output-dir", output / "sensitivity-budget-7")
    run("price-shocks", "run_price_shock_subgroups.py", plan, output / "sensitivity-budget-7/price-sensitivity.csv",
        output / "sensitivity-budget-7/price-shock-by-intention.csv")
    run("weights", "run_weight_checks.py", data, groups, frontier, "--output-dir", output / "weight-validation")
    run("budget-checks", "run_budget_checks.py", data, groups, frontier, output / "budget-validation")
    for actual in output.glob("*/*.csv"):
        same_csv(actual, results / actual.relative_to(output))

    run("budget-smoke", "run_budget_search.py", data, groups, "--max-budget", 2,
        "--output-dir", output / "budget-smoke")
    run("nested-smoke", "run_nested_budget_search.py", plan, "--max-budget", 2, "--outer-fold", 0,
        "--output-dir", output / "nested-smoke")
    for actual, expected in (
        (output / "budget-smoke/budget-frontier.csv", frontier),
        (output / "nested-smoke/outer-0/inner-frontier.csv",
         results / "nested-budget-stability/outer-0/inner-frontier.csv"),
    ):
        keys = ["schedule", "budget", "cost", "predictors", "cv_log_loss"]
        left = pd.read_csv(actual)[keys].reset_index(drop=True)
        right = pd.read_csv(expected).query("budget <= 2")[keys].reset_index(drop=True)
        assert_frame_equal(left, right, check_exact=False, rtol=0, atol=1e-10)

    nested = results / "nested-budget-stability"
    originals = [json.loads(path.read_text()) for path in sorted(nested.glob("outer-*/result.json"))]
    saved = pd.read_csv(nested / "outer-results.csv")
    assert_frame_equal(pd.DataFrame(originals), saved, check_exact=False, rtol=0, atol=1e-10)
    if saved.outer_fold.tolist() != list(range(5)) or saved.n_validation.sum() != config["training_rows"]:
        raise ValueError("Saved outer-fold results do not account for the full training sample.")
    print("Verified saved CSVs and both search smoke tests.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "work/reproduction")
    reproduce(parser.parse_args().output_dir.resolve())
