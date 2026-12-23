"""Compare pooled turnout models under alternative predictor costs on fixed CES folds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import PredefinedSplit
from statsmodels.tools.sm_exceptions import PerfectSeparationError, PerfectSeparationWarning

from turnout_models import _fit


EXAMPLE_COSTS = {
    "Equal cost": {},
    "Voting history and registration cost more": {
        "no_vote_2020": 2, "presvote16post": 2, "votereg": 2,
    },
    "Income and homeownership cost more": {"faminc": 2, "ownhome": 2},
}


def prepare_folds(train):
    train = train.assign(intent=train["intent"].astype("category"))
    return [(train.iloc[fit], train.iloc[val]) for fit, val in PredefinedSplit(train["fold"]).split()]


def init_worker(train, groups):
    global worker_folds, worker_groups, worker_n
    worker_folds, worker_groups, worker_n = prepare_folds(train), groups, len(train)


def score_subset(subset):
    predictors = list(dict.fromkeys(column for group in subset for column in worker_groups[group]))
    loss = 0.0
    try:
        for fold, (fit, val) in enumerate(worker_folds):
            with warnings.catch_warnings():
                warnings.simplefilter("error", PerfectSeparationWarning)
                _, _, prediction = _fit(fit, val, "voted", ["intent", *predictors])
            loss += log_loss(val["voted"], prediction, labels=[0, 1], normalize=False)
    except (ValueError, np.linalg.LinAlgError, PerfectSeparationError, PerfectSeparationWarning) as error:
        if not subset:
            raise
        return None, (subset, fold, str(error))
    return loss / worker_n, None


def search(train, groups, schedules, max_budget, workers=1):
    """Score each affordable subset once, then reuse its score across schedules."""
    if set(train["fold"]) != set(range(5)):
        raise ValueError("Expected training folds 0 through 4.")
    if train[["intent", "voted", *(column for cols in groups.values() for column in cols)]].isna().any().any():
        raise ValueError("The budget search requires a common sample with complete predictors.")
    if workers == 1:
        init_worker(train, groups)
        return search_subsets(groups, schedules, max_budget, lambda subsets: map(score_subset, subsets))
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(train, groups)) as pool:
        return search_subsets(
            groups, schedules, max_budget, lambda subsets: pool.map(score_subset, subsets, chunksize=16)
        )


def search_subsets(groups, schedules, max_budget, score_batch):
    frontiers = {name: [None] * (max_budget + 1) for name in schedules}
    failures = []
    n_scored = 0
    # Each group has positive integer cost, so no larger subset can be affordable.
    for size in range(min(len(groups), max_budget) + 1):
        affordable = {}
        for subset in combinations(groups, size):
            costs = {name: sum(cost.get(g, 1) for g in subset) for name, cost in schedules.items()}
            if min(costs.values()) <= max_budget:
                affordable[subset] = costs
        for subset, (score, failure) in zip(affordable, score_batch(affordable), strict=True):
            if failure is not None:
                failures.append(failure)
                continue
            n_scored += 1
            for name, cost in affordable[subset].items():
                for budget in range(cost, max_budget + 1):
                    incumbent = frontiers[name][budget]
                    candidate = (score, cost, subset)
                    if incumbent is None or candidate < incumbent:
                        frontiers[name][budget] = candidate
        print(f"Finished subsets of size {size} ({n_scored:,} scored, {len(failures):,} failed).", flush=True)

    rows = []
    for name, winners in frontiers.items():
        previous = None
        for budget, (loss, cost, subset) in enumerate(winners):
            rows.append({
                "schedule": name, "budget": budget, "cost": cost,
                "predictors": " + ".join(subset) or "Intention only",
                "cv_log_loss": loss,
                "marginal_gain": previous - loss if previous is not None else np.nan,
                "gap_to_best_in_range": loss - winners[-1][0],
            })
            previous = loss
    return pd.DataFrame(rows), failures


def plot_frontiers(results, output):
    fig, (level, marginal) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for name, scores in results.groupby("schedule", sort=False):
        line, = level.plot(scores["budget"], scores["cv_log_loss"], "o-", label=name)
        marginal.plot(scores["budget"], scores["marginal_gain"], "o-", color=line.get_color())
    level.set(title="Best affordable model", ylabel="CV log loss (lower is better)")
    marginal.set(title="Gain from one more budget unit", ylabel="Reduction in CV log loss")
    marginal.axhline(0, color="0.6", linewidth=1)
    for ax in (level, marginal):
        ax.set(xlabel="Budget (hypothetical cost units)", xticks=sorted(results["budget"].unique()))
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="outside lower center", ncols=1 if results["schedule"].nunique() > 3 else 3,
               fontsize=8, frameon=False)
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("predictor_groups", type=Path)
    parser.add_argument("--max-budget", type=int, default=4)
    parser.add_argument("--costs", type=Path, help="JSON mapping schedule names to group cost overrides. Default cost is one.")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--workers", type=int, default=1, help="Parallel scoring processes.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.max_budget < 1:
        parser.error("--max-budget must be positive")
    groups = json.loads(args.predictor_groups.read_text())
    groups.pop("intent", None)
    schedules = json.loads(args.costs.read_text()) if args.costs else EXAMPLE_COSTS
    if not isinstance(schedules, dict) or not schedules or any(
        not isinstance(costs, dict) or any(
            group not in groups or type(cost) is not int or cost < 1 for group, cost in costs.items()
        )
        for costs in schedules.values()
    ):
        parser.error("Costs must map schedule names to known predictor groups with positive integer costs.")
    columns = ["split", "fold", "intent", "voted", *(column for cols in groups.values() for column in cols)]
    data = pd.read_csv(args.data, usecols=columns)
    train = data.loc[data["split"].eq("train")]
    results, failures = search(train, groups, schedules, args.max_budget, args.workers)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "budget-frontier.csv", index=False)
    plot_frontiers(results, args.output_dir / "budget-level-off.png")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    for subset, fold, error in failures:
        print(f"Failed {subset} on fold {fold}: {error}")


if __name__ == "__main__":
    main()
