"""Vary predictor prices at fixed budget 7 using the prepared CES training folds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import combinations
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_budget_search import init_worker, score_subset


BUDGET = 7
CONCEPTS = {
    "Demographics": ("age", "gender4", "raceeth"),
    "Socioeconomic and household": ("faminc", "educ", "employ", "ownhome", "marstat"),
    "Geography": ("region", "urbancity"),
    "Voting history and registration": ("no_vote_2020", "presvote16post", "votereg"),
    "Political orientation and engagement": ("pid7", "ideo5", "newsint"),
}
LABELS = dict(zip(
    ("age", "faminc", "no_vote_2020", "gender4", "raceeth", "region", "urbancity",
     "marstat", "educ", "ownhome", "employ", "newsint", "votereg", "pid7", "ideo5", "presvote16post"),
    ("Age", "Family income", "2020 voting history", "Gender", "Race and ethnicity", "Region",
     "Urbanicity", "Marital status", "Education", "Homeownership", "Employment", "News interest",
     "Voter registration", "Party identification", "Ideology", "2016 presidential vote"),
    strict=True,
))


def collect_scores(train, groups, output, workers):
    columns = ["subset", "cv_log_loss", "failed_fold", "error"]
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(train, groups)) as pool:
        with output.open("x", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(columns)
            for size in range(BUDGET + 1):
                subsets = list(combinations(groups, size))
                for subset, (loss, failure) in zip(
                    subsets, pool.map(score_subset, subsets, chunksize=16), strict=True
                ):
                    writer.writerow([json.dumps(subset), loss, *(failure[1:] if failure else ("", ""))])
                file.flush()
                print(f"Saved scores through {size} predictors.", flush=True)


def evaluate(cache, groups):
    scored = pd.read_csv(cache)
    subsets = [tuple(json.loads(value)) for value in scored["subset"]]
    expected = {subset for size in range(BUDGET + 1) for subset in combinations(groups, size)}
    if len(subsets) != len(expected) or set(subsets) != expected:
        raise ValueError("Score cache must contain every subset through budget 7 exactly once.")

    candidates = sorted(
        (loss, len(subset), subset)
        for subset, loss in zip(subsets, scored["cv_log_loss"], strict=True)
        if np.isfinite(loss)
    )
    base_loss, _, base_subset = candidates[0]
    rows = []
    families = {"Individual": {LABELS[g]: (g,) for g in groups}, "Conceptual": CONCEPTS}
    for kind, scenarios in families.items():
        for name, affected in scenarios.items():
            for price in (1, 2, 3):
                affected_set = set(affected)
                def cost(subset):
                    return len(subset) + (price - 1) * len(affected_set.intersection(subset))

                loss, spend, winner = min(
                    (loss, cost(subset), subset)
                    for loss, _, subset in candidates
                    if cost(subset) <= BUDGET
                )
                rows.append({
                    "type": kind, "price_raised_for": name, "price_per_affected_predictor": price,
                    "equal_cost_winner_still_affordable": cost(base_subset) <= BUDGET,
                    "winner_changed": winner != base_subset, "cost": spend,
                    "winning_predictors": " + ".join(winner),
                    "entered": " + ".join(g for g in winner if g not in base_subset),
                    "left": " + ".join(g for g in base_subset if g not in winner),
                    "cv_log_loss": loss, "extra_log_loss_vs_equal_cost": loss - base_loss,
                })
    return pd.DataFrame(rows), scored["cv_log_loss"].isna().sum()


def plot(results, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 8), layout="constrained")
    changes = results.loc[results["price_per_affected_predictor"].gt(1)]
    limit = max(.001, changes["extra_log_loss_vs_equal_cost"].max())
    for ax, kind in zip(axes, ("Individual", "Conceptual"), strict=True):
        data = changes.loc[changes["type"].eq(kind)].pivot(
            index="price_raised_for", columns="price_per_affected_predictor",
            values="extra_log_loss_vs_equal_cost",
        ).sort_values(3, ascending=False)
        im = ax.imshow(data, vmin=0, vmax=limit, cmap="Blues", aspect="auto")
        ax.set_yticks(range(len(data)), data.index)
        ax.set_xticks([0, 1], ["2 units", "3 units"])
        ax.set_title("Price of one predictor" if kind == "Individual" else "Price of each member of a conceptual group")
        for i, j in np.ndindex(data.shape):
            value = data.iloc[i, j]
            ax.text(j, i, f"{value:.5f}", va="center", ha="center",
                    color="white" if value > .6 * limit else "#142535")
    fig.colorbar(im, ax=axes, shrink=.55, label="Extra cross-validated log loss vs. equal costs")
    fig.suptitle("Sensitivity to predictor prices at budget 7", weight="bold")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("predictor_groups", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scores", type=Path, help="Reuse an existing complete score CSV for the same data.")
    args = parser.parse_args()
    groups = json.loads(args.predictor_groups.read_text())
    groups.pop("intent", None)
    members = [group for members in CONCEPTS.values() for group in members]
    if len(members) != len(groups) or set(members) != set(groups):
        parser.error("The conceptual groups must partition the optional predictor groups.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache = args.scores or args.output_dir / "subset-scores.csv"
    if args.scores is None:
        predictors = [c for columns in groups.values() for c in columns]
        columns = ["split", "fold", "intent", "voted", *predictors]
        data = pd.read_csv(args.data, usecols=columns)
        train = data.loc[data["split"].eq("train")]
        if set(train["fold"]) != set(range(5)) or train[columns].isna().any().any():
            raise ValueError("Expected complete training data with the five assigned folds.")
        collect_scores(train, groups, cache, args.workers)

    results, failures = evaluate(cache, groups)
    results.to_csv(args.output_dir / "price-sensitivity.csv", index=False)
    plot(results, args.output_dir / "price-sensitivity.png")
    print(f"Completed price sensitivity. Excluded {failures} failed fits.", flush=True)


if __name__ == "__main__":
    main()
