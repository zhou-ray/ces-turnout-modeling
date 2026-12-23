"""Verify and evaluate the frozen equal-cost models on the original CES split."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import PredefinedSplit

from turnout_models import _fit, weighted_predict


def score(data, outcome, prediction, weight):
    return log_loss(data[outcome], prediction, labels=[0, 1], sample_weight=weight)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    root = args.plan.parent
    mapping = json.loads((root / plan["predictor_mapping"]).read_text())
    outcome, intention = plan["outcome"], plan["intention"]
    fit_weight = plan["weight_sensitivity"]["fit_weight"]
    score_weight = plan["weight_sensitivity"]["score_weight"]
    specs = plan["specifications"]
    designs = {
        spec["name"]: [intention, *(col for group in spec["optional_groups"] for col in mapping[group])]
        for spec in specs
    }
    columns = list(dict.fromkeys([
        "split", "fold", outcome, fit_weight, score_weight, *(c for cols in designs.values() for c in cols)
    ]))
    data = pd.read_csv(root / plan["data"], usecols=columns)
    train = data.loc[data["split"].eq("train")].copy()
    train[intention] = train[intention].astype("category")
    if len(train) != plan["training_rows"] or set(train["fold"]) != set(range(5)):
        raise ValueError("The training rows or folds differ from the frozen plan.")

    frontier = pd.read_csv(root / plan["validation_frontier"])
    reference = frontier.loc[frontier["schedule"].eq(plan["reference_cost"]["name"])].set_index("budget")
    folds = list(PredefinedSplit(train["fold"].to_numpy()).split())
    validation_rows = []
    for spec in specs:
        name, budget = spec["name"], spec["budget"]
        predictors = " + ".join(spec["optional_groups"]) or "Intention only"
        if predictors != reference.loc[budget, "predictors"]:
            raise ValueError(f"{name} differs from the frozen frontier.")
        predictions = np.full(len(train), np.nan)
        for fit, val in folds:
            predictions[val] = _fit(train.iloc[fit], train.iloc[val], outcome, designs[name])[2]
        observed = score(train, outcome, predictions, None)
        expected = reference.loc[budget, "cv_log_loss"]
        if not np.isclose(observed, expected, rtol=0, atol=1e-10):
            raise ValueError(f"{name} training CV differs from the frozen frontier.")
        validation_rows.append({"model": name, "cv_log_loss": observed, "saved_cv_log_loss": expected})

    test = data.loc[data["split"].eq("test")].copy()
    if len(test) != plan["test_rows"] or not test["fold"].eq(-1).all():
        raise ValueError("The test rows differ from the frozen plan.")
    for sample in (train, test):
        if sample.isna().any().any() or set(sample[outcome]) != {0, 1}:
            raise ValueError("Expected complete predictors and binary outcomes in both splits.")
        weights = sample[[fit_weight, score_weight]].to_numpy(dtype=float)
        if not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("Expected positive, finite survey weights.")

    rows = []
    for name, design in designs.items():
        predictions = {
            "Unweighted": _fit(train, test, outcome, design)[2],
            "vvweight": weighted_predict(train, test, outcome, design, fit_weight),
        }
        for scheme, pred in predictions.items():
            weights = None if scheme == "Unweighted" else test[score_weight].to_numpy()
            masks = {"Overall": np.ones(len(test), dtype=bool)}
            masks.update({label: test[intention].eq(label).to_numpy() for label in sorted(test[intention].unique())})
            for label, mask in masks.items():
                rows.append({
                    "analysis": scheme, "model": name, "intention": label,
                    "n_test": int(mask.sum()),
                    "log_loss": score(test.loc[mask], outcome, pred[mask], None if weights is None else weights[mask]),
                })

    scores = pd.DataFrame(rows)
    contrasts = scores.pivot(index=["analysis", "intention", "n_test"], columns="model", values="log_loss").reset_index()
    contrasts["budget_7_minus_budget_10"] = contrasts["Budget 7"] - contrasts["Budget 10"]
    contrasts["intention_only_minus_budget_7"] = contrasts["Intention only"] - contrasts["Budget 7"]
    contrasts["intention_only_minus_budget_10"] = contrasts["Intention only"] - contrasts["Budget 10"]

    args.output_dir.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(validation_rows).to_csv(args.output_dir / "validation-verification.csv", index=False)
    scores.to_csv(args.output_dir / "test-log-loss.csv", index=False)
    contrasts.to_csv(args.output_dir / "test-contrasts.csv", index=False)
    print(contrasts.to_string(index=False))


if __name__ == "__main__":
    main()
