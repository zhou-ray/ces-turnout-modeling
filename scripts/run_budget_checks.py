"""Check budget choices across training folds, intention groups, and tolerances."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import PredefinedSplit, StratifiedKFold

from turnout_models import _fit, compare_turnout_models


def cv_scores(train, predictors, splits):
    pred = np.full(len(train), np.nan)
    for fit, val in splits:
        _, _, pred[val] = _fit(train.iloc[fit], train.iloc[val], "voted", ["intent", *predictors])
    if not np.isfinite(pred).all():
        raise ValueError("Some respondents are missing validation predictions.")
    masks = {"Overall": np.ones(len(train), dtype=bool)}
    masks.update({label: train.intent.eq(label).to_numpy() for label in train.intent.cat.categories})
    return {
        label: log_loss(train.voted[mask], pred[mask], labels=[0, 1])
        for label, mask in masks.items()
    }


def plot_gaps(results, output):
    group_order = ["Overall", "definitely", "plan before Nov 5", "probably", "undecided", "no"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharex=True, sharey=True, layout="constrained")
    for ax, (scenario, data) in zip(axes, results.groupby("schedule", sort=False), strict=True):
        original = data.loc[data.split.eq("Original folds")].set_index("intention").loc[group_order]
        repeats = data.loc[~data.split.eq("Original folds")]
        ranges = repeats.groupby("intention").gap.agg(["min", "max", "mean"]).loc[group_order]
        y = np.arange(len(group_order))
        ax.hlines(y, ranges["min"], ranges["max"], color="#638391", label="Range across 10 runs")
        ax.scatter(ranges["mean"], y, c="#087e8b", label="Mean across 10 runs", zorder=3)
        ax.scatter(original.gap, y, marker="D", facecolors="white", edgecolors="#423783",
                   label="Original folds", zorder=4)
        ax.axvline(0, color="0.45", lw=1, ls=":")
        ax.set_title(scenario.replace(" and ", " and\n"), fontsize=10)
        ax.set_xlabel("CV log-loss gap (positive favors budget 10)", fontsize=9)
        ax.grid(axis="x", alpha=.2)
        ax.set_yticks(y, [name.title() for name in group_order])
    axes[0].invert_yaxis()
    fig.suptitle("Extra validation log loss at budget 7 versus budget 10", weight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("groups", type=Path)
    parser.add_argument("frontier", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train = pd.read_csv(args.data).loc[lambda df: df.split.eq("train")].copy()
    train["intent"] = train.intent.astype("category")
    if set(train.fold) != set(range(5)):
        raise ValueError("Expected five original training folds.")
    groups = json.loads(args.groups.read_text())
    frontier = pd.read_csv(args.frontier)
    original = list(PredefinedSplit(train.fold).split())
    strata = pd.MultiIndex.from_frame(train[["intent", "voted"]]).factorize()[0]
    splits = {"Original folds": original}
    for seed in range(10):
        splits[f"Repeat {seed + 1}"] = list(StratifiedKFold(
            n_splits=5, shuffle=True, random_state=seed
        ).split(train, strata))

    rows, separate, tolerances = [], [], []
    cache = {}
    for schedule, block in frontier.groupby("schedule", sort=False):
        block = block.set_index("budget").sort_index()
        for tolerance in (.001, .002, .003, .004):
            budget = block.index[block.gap_to_best_in_range.le(tolerance)][0]
            tolerances.append({"schedule": schedule, "tolerance": tolerance, "lowest_budget": budget})
        picks = block.loc[[7, 10], "predictors"]
        for budget, names in picks.items():
            predictors = [column for group in names.split(" + ") for column in groups[group]]
            if names not in cache:
                cache[names] = {name: cv_scores(train, predictors, fold) for name, fold in splits.items()}
            original_score = cache[names]["Original folds"]["Overall"]
            if not np.isclose(original_score, block.loc[budget, "cv_log_loss"], rtol=0, atol=1e-10):
                raise ValueError(f"Original score mismatch for {schedule}, budget {budget}.")
            try:
                models, _ = compare_turnout_models(train, "voted", "intent", predictors, fold_column="fold")
                loss = models.set_index("model").loc["separate", "cv_log_loss"]
                separate.append({"schedule": schedule, "budget": budget, "separate_cv_log_loss": loss})
            except (ValueError, np.linalg.LinAlgError) as error:
                separate.append({"schedule": schedule, "budget": budget, "failure": str(error)})
        for name in splits:
            seven, ten = (cache[names][name] for names in picks)
            for group in seven:
                rows.append({
                    "schedule": schedule, "split": name, "intention": group,
                    "budget_7_cv_log_loss": seven[group], "budget_10_cv_log_loss": ten[group],
                    "gap": seven[group] - ten[group],
                })
    results = pd.DataFrame(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output / "validation-budget-gaps.csv", index=False)
    pd.DataFrame(separate).to_csv(args.output / "separate-fit-checks.csv", index=False)
    pd.DataFrame(tolerances).to_csv(args.output / "budget-tolerances.csv", index=False)
    plot_gaps(results, args.output / "budget-7-vs-10.png")
    print(results.loc[results.split.eq("Original folds"), ["schedule", "intention", "gap"]].to_string(index=False))
    print(results.loc[results.intention.eq("Overall") & ~results.split.eq("Original folds")]
          .groupby("schedule").gap.agg(["min", "max", "mean"]).to_string())
    print(pd.DataFrame(separate).to_string(index=False))
    print(pd.DataFrame(tolerances).pivot(index="schedule", columns="tolerance", values="lowest_budget").to_string())


if __name__ == "__main__":
    main()
