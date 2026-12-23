"""Run a training-only comparison using the prepared 2024 CES data and folds."""

import argparse
import json
from pathlib import Path

import pandas as pd

from turnout_models import compare_turnout_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("predictor_groups", type=Path)
    parser.add_argument("--groups", nargs="+", default=["age", "faminc", "no_vote_2020"])
    args = parser.parse_args()

    with args.predictor_groups.open() as config:
        groups = json.load(config)
    unknown = set(args.groups) - (groups.keys() - {"intent"})
    if unknown:
        parser.error(f"Unknown or reserved predictor groups: {', '.join(sorted(unknown))}")
    predictors = list(dict.fromkeys(column for group in args.groups for column in groups[group]))

    data = pd.read_csv(args.data, usecols=["split", "fold", "intent", "voted", *predictors])
    train = data.loc[data["split"].eq("train")]
    models, folds, scores = compare_turnout_models(
        train, "voted", "intent", predictors, fold_column="fold",
        include_intention_scores=True,
    )
    print("Predictor groups:", ", ".join(args.groups))
    print(pd.crosstab(train["intent"], train["voted"]).to_string())
    print(models.to_string(index=False))
    print(folds.pivot(index="fold", columns="model", values="log_loss").to_string())
    print(scores.pivot(index=["intention", "n_validation"], columns="model", values="cv_log_loss").to_string())


if __name__ == "__main__":
    main()
