"""Evaluate how CES survey weights affect the selected turnout models."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import PredefinedSplit

from turnout_models import _fit, weighted_predict


WEIGHTS = ("vvweight", "commonweight")


def cv_predictions(train, folds, predictors, weight_column=None):
    columns = ["intent", *predictors]
    predictions = np.full(len(train), np.nan)
    for fold, (fit, val) in enumerate(folds):
        fitting, validation = train.iloc[fit], train.iloc[val]
        if weight_column is None:
            predictions[val] = _fit(fitting, validation, "voted", columns)[2]
            continue

        try:
            predictions[val] = weighted_predict(fitting, validation, "voted", columns, weight_column)
        except ValueError as error:
            raise ValueError(f"{weight_column}, fold {fold}: {error}") from error
    if not np.isfinite(predictions).all():
        raise ValueError("Some training respondents have no finite validation prediction.")
    return predictions


def evaluate(train, groups, winners):
    if set(train["fold"]) != set(range(5)):
        raise ValueError("Expected training fold IDs 0 through 4.")
    if train.isna().any().any() or set(train["voted"]) != {0, 1}:
        raise ValueError("Expected complete inputs and binary turnout.")
    weights = train[list(WEIGHTS)].to_numpy(dtype=float)
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Expected positive, finite CES weights for every training respondent.")

    train = train.assign(intent=train["intent"].astype("category"))
    folds = list(PredefinedSplit(train["fold"].to_numpy(dtype=int)).split())
    categories = [("Overall", np.ones(len(train), dtype=bool))]
    categories += [(level, train["intent"].eq(level).to_numpy()) for level in train["intent"].cat.categories]
    y = train["voted"].to_numpy()
    score_weights = {"equal": np.ones(len(train))}
    score_weights.update({column: train[column].to_numpy(dtype=float) for column in WEIGHTS})

    descriptions = []
    for category, mask in categories:
        for scheme, weight in score_weights.items():
            w = weight[mask]
            descriptions.append({
                "intention": category, "score_weight": scheme, "n_respondents": int(mask.sum()),
                "turnout_rate": np.average(y[mask], weights=w),
                "kish_effective_n": w.sum() ** 2 / np.square(w).sum(),
            })

    scores = []
    predictions = {}
    candidates = pd.concat([
        pd.DataFrame([{"schedule": "Intention only", "budget": 0, "predictors": "Intention only"}]),
        winners,
    ], ignore_index=True)
    for row in candidates.itertuples(index=False):
        keys = () if row.predictors == "Intention only" else tuple(row.predictors.split(" + "))
        cols = list(dict.fromkeys(col for key in keys for col in groups[key]))
        for fit_weight in ("equal", *WEIGHTS):
            cache_key = (keys, fit_weight)
            if cache_key not in predictions:
                predictions[cache_key] = cv_predictions(
                    train, folds, cols, None if fit_weight == "equal" else fit_weight
                )
            pred = predictions[cache_key]
            schemes = score_weights if fit_weight == "equal" else (fit_weight,)
            for scheme in schemes:
                for category, mask in categories:
                    scores.append({
                        "schedule": row.schedule, "budget": row.budget, "predictors": row.predictors,
                        "fit_weight": fit_weight, "score_weight": scheme, "intention": category,
                        "cv_log_loss": log_loss(y[mask], pred[mask], sample_weight=score_weights[scheme][mask],
                                                labels=[0, 1]),
                    })
    scores = pd.DataFrame(scores)
    gaps = scores.loc[scores["budget"].isin([7, 10])].pivot(
        index=["schedule", "fit_weight", "score_weight", "intention"],
        columns="budget", values="cv_log_loss",
    ).rename(columns={7: "budget_7_log_loss", 10: "budget_10_log_loss"}).reset_index()
    gaps["extra_log_loss_at_budget_7"] = gaps["budget_7_log_loss"] - gaps["budget_10_log_loss"]
    return pd.DataFrame(descriptions), scores, gaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("predictor_groups", type=Path)
    parser.add_argument("frontier", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    groups = json.loads(args.predictor_groups.read_text())
    frontier = pd.read_csv(args.frontier)
    winners = frontier.loc[frontier["budget"].isin([7, 10]), ["schedule", "budget", "predictors"]]
    if winners.empty or not winners.groupby("schedule")["budget"].agg(list).map(
        lambda budgets: sorted(budgets) == [7, 10]
    ).all():
        raise ValueError("Expected one budget-7 and one budget-10 winner per cost schedule.")
    predictors = {key for subset in winners["predictors"] for key in subset.split(" + ")}
    predictors.discard("Intention only")
    columns = ["split", "fold", "intent", "voted", *WEIGHTS,
               *(col for key in sorted(predictors) for col in groups[key])]
    data = pd.read_csv(args.data, usecols=columns)
    train = data.loc[data["split"].eq("train")]
    turnout, scores, gaps = evaluate(train, groups, winners)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    turnout.to_csv(args.output_dir / "weighted-turnout.csv", index=False)
    scores.to_csv(args.output_dir / "weighted-validation.csv", index=False)
    gaps.to_csv(args.output_dir / "weighted-budget-gaps.csv", index=False)
    print(gaps.loc[gaps["intention"].eq("Overall")].drop(columns="intention").to_string(index=False))


if __name__ == "__main__":
    main()
