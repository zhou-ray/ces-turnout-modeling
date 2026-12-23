"""Compare budget-7 price scenarios by voting intention on the training folds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import PredefinedSplit

from run_budget_checks import cv_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("sensitivity", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    root = args.plan.parent
    groups = json.loads((root / plan["predictor_mapping"]).read_text())
    scenarios = pd.read_csv(args.sensitivity)
    costs = "price_per_affected_predictor"
    shocks = scenarios.loc[scenarios["price_raised_for"].isin([
        "2020 voting history", "Socioeconomic and household",
    ])]
    baseline = shocks.loc[shocks[costs].eq(1)]
    if len(shocks) != 6 or baseline["winning_predictors"].nunique() != 1 or not shocks["cost"].le(7).all():
        raise ValueError("Expected two budget-7 scenarios with a shared equal-cost baseline.")

    data = pd.read_csv(root / plan["data"])
    train = data.loc[data["split"].eq("train")].copy()
    if len(train) != plan["training_rows"] or set(train["fold"]) != set(range(5)):
        raise ValueError("Expected the original training folds.")
    train["intent"] = train["intent"].astype("category")
    folds = list(PredefinedSplit(train["fold"]).split())
    counts = train["intent"].value_counts().to_dict()

    scores = {}
    for row in shocks.itertuples(index=False):
        subset = row.winning_predictors
        if subset not in scores:
            predictors = [column for group in subset.split(" + ") for column in groups[group]]
            scores[subset] = cv_scores(train, predictors, folds)
        if not np.isclose(scores[subset]["Overall"], row.cv_log_loss, rtol=0, atol=1e-10):
            raise ValueError(f"Overall validation loss differs from the saved result: {subset}")

    baseline_scores = scores[baseline["winning_predictors"].iloc[0]]
    rows = []
    for row in shocks.loc[shocks[costs].gt(1)].itertuples(index=False):
        gaps = {}
        for intention, loss in scores[row.winning_predictors].items():
            gap = loss - baseline_scores[intention]
            gaps[intention] = gap
            rows.append({
                "price_raised_for": row.price_raised_for,
                costs: row.price_per_affected_predictor,
                "intention": intention,
                "n_validation": len(train) if intention == "Overall" else counts[intention],
                "equal_cost_log_loss": baseline_scores[intention],
                "scenario_log_loss": loss,
                "extra_log_loss": gap,
            })
        if not np.isclose(gaps["Overall"], np.average(
            [gaps[group] for group in counts], weights=list(counts.values())
        )):
            raise ValueError("Intention-group gaps do not reconcile to the overall gap.")
    result = pd.DataFrame(rows)
    with args.output.open("x") as file:
        result.to_csv(file, index=False)
    print(result.pivot(index="intention", columns=["price_raised_for", costs], values="extra_log_loss")
          .to_string(float_format=lambda value: f"{value:+.5f}"))


if __name__ == "__main__":
    main()
