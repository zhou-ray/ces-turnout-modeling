"""Bootstrap paired budget-model losses from the original training validation folds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import PredefinedSplit

from run_weight_checks import cv_predictions


def respondent_losses(outcomes, predictions):
    eps = np.finfo(predictions.dtype).eps
    probabilities = np.clip(predictions, eps, 1 - eps)
    return -np.where(outcomes == 1, np.log(probabilities), np.log1p(-probabilities))


def bootstrap_means(gaps, replicates, rng):
    means = np.empty(replicates)
    for start in range(0, replicates, 64):
        stop = min(start + 64, replicates)
        indices = rng.integers(len(gaps), size=(stop - start, len(gaps)))
        means[start:stop] = gaps[indices].mean(axis=1)
    return means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("--replicates must be positive.")

    plan = json.loads(args.plan.read_text())
    root = args.plan.parent
    groups = json.loads((root / plan["predictor_mapping"]).read_text())
    rule = plan["budget_rule"]
    budgets = (rule["selected_budget"], rule["reference_budget"])
    designs = {
        spec["budget"]: [column for group in spec["optional_groups"] for column in groups[group]]
        for spec in plan["specifications"] if spec["budget"] in budgets
    }
    data = pd.read_csv(root / plan["data"])
    train = data.loc[data["split"].eq("train")].copy()
    if len(train) != plan["training_rows"] or set(train["fold"]) != set(range(5)):
        raise ValueError("Expected the original training folds.")
    train["intent"] = train["intent"].astype("category")
    folds = list(PredefinedSplit(train["fold"]).split())
    outcomes = train["voted"].to_numpy()
    frontier = pd.read_csv(root / plan["validation_frontier"])
    expected = frontier.loc[frontier["schedule"].eq(plan["reference_cost"]["name"])].set_index("budget")
    losses = {}
    for budget in budgets:
        predictions = cv_predictions(train, folds, designs[budget])
        losses[budget] = respondent_losses(outcomes, predictions)
        if not np.isclose(losses[budget].mean(), expected.loc[budget, "cv_log_loss"], rtol=0, atol=1e-10):
            raise ValueError(f"Budget {budget} does not reproduce the saved validation loss.")

    differences = losses[budgets[0]] - losses[budgets[1]]
    masks = {"Overall": np.ones(len(train), dtype=bool)}
    masks.update({level: train["intent"].eq(level).to_numpy() for level in train["intent"].cat.categories})
    rng = np.random.default_rng(args.seed)
    rows = []
    for intention, mask in masks.items():
        paired = differences[mask]
        draws = bootstrap_means(paired, args.replicates, rng)
        lower, upper = np.quantile(draws, [0.025, 0.975])
        rows.append({
            "intention": intention, "n_respondents": len(paired), "observed_gap": paired.mean(),
            "bootstrap_lower_95": lower, "bootstrap_upper_95": upper,
            "fraction_within_tolerance": np.mean(draws <= rule["maximum_extra_validation_log_loss"]),
            "replicates": args.replicates, "seed": args.seed,
        })
    result = pd.DataFrame(rows)
    with args.output.open("x") as file:
        result.to_csv(file, index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
