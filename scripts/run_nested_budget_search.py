"""Rerun equal-cost budget selection inside each original CES training fold."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
from itertools import islice
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

from run_budget_search import init_worker, score_subset, search_subsets
from turnout_models import _fit


def atomic_write(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def checkpointed_scores(pool, candidates, folder, size):
    """Persist complete batches before passing their scores to the frontier search."""
    pending = iter(candidates)
    block = 0
    while subsets := list(islice(pending, 256)):
        path = folder / f"size-{size:02d}-batch-{block:03d}.json"
        if path.exists():
            records = json.loads(path.read_text())
            if [tuple(record[0]) for record in records] != subsets:
                raise ValueError(f"Checkpoint candidates differ from the current run: {path}")
        else:
            results = pool.map(score_subset, subsets, chunksize=8)
            records = [[subset, score, failure] for subset, (score, failure) in zip(subsets, results, strict=True)]
            atomic_write(path, json.dumps(records))
        for _, score, failure in records:
            yield score, failure
        block += 1


def outer_search(train, groups, outer_fold, max_budget, tolerance, workers, folder):
    outer_train = train.loc[train["fold"].ne(outer_fold)].copy()
    outer_val = train.loc[train["fold"].eq(outer_fold)]
    strata = pd.factorize(pd.MultiIndex.from_frame(outer_train[["intent", "voted"]]))[0]
    if np.bincount(strata).min() < 3:
        raise ValueError(f"Outer fold {outer_fold}: too few rows in an intention–outcome stratum.")
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=outer_fold)
    for inner_fold, (_, validation) in enumerate(splitter.split(outer_train, strata)):
        outer_train.iloc[validation, outer_train.columns.get_loc("fold")] = inner_fold

    folder.mkdir(parents=True, exist_ok=True)
    print(f"Outer fold {outer_fold}: {len(outer_train):,} inner-search rows; {len(outer_val):,} outer validation rows.", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(outer_train, groups)) as pool:
        def score_batch(candidates):
            if not candidates:
                return iter(())
            size = len(next(iter(candidates)))
            return checkpointed_scores(pool, candidates, folder, size)

        frontier, failures = search_subsets(
            groups, {"Equal cost": {}}, max_budget, score_batch,
        )
    atomic_write(folder / "inner-frontier.csv", frontier.to_csv(index=False))
    atomic_write(folder / "fit-failures.json", json.dumps(failures))
    reference = frontier.iloc[-1]
    selected = frontier.loc[frontier["gap_to_best_in_range"].le(tolerance)].iloc[0]

    def outer_loss(row):
        group_names = [] if row.cost == 0 else row.predictors.split(" + ")
        columns = ["intent", *(c for group in group_names for c in groups[group])]
        pred = _fit(outer_train, outer_val, "voted", columns)[2]
        return log_loss(outer_val["voted"], pred, labels=[0, 1])

    selected_loss = outer_loss(selected)
    reference_loss = outer_loss(reference)
    return {
        "outer_fold": outer_fold, "n_validation": len(outer_val),
        "selected_budget": int(selected.budget), "selected_predictors": selected.predictors,
        "reference_budget": max_budget, "reference_predictors": reference.predictors,
        "selected_inner_log_loss": selected.cv_log_loss, "reference_inner_log_loss": reference.cv_log_loss,
        "selected_outer_log_loss": selected_loss, "reference_outer_log_loss": reference_loss,
        "extra_outer_log_loss": selected_loss - reference_loss,
        "within_tolerance": bool(selected_loss - reference_loss <= tolerance),
        "failed_subsets": len(failures),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--outer-fold", type=int, choices=range(5), nargs="+", default=list(range(5)))
    parser.add_argument("--max-budget", type=int, help="Override the frozen reference budget for a smoke run.")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    root = args.plan.parent
    groups = json.loads((root / plan["predictor_mapping"]).read_text())
    groups.pop("intent", None)
    max_budget = plan["budget_rule"]["reference_budget"] if args.max_budget is None else args.max_budget
    tolerance = plan["budget_rule"]["maximum_extra_validation_log_loss"]
    if args.workers < 1 or not 1 <= max_budget <= len(groups):
        parser.error("Use a positive worker count and a budget between 1 and the number of groups.")
    if plan["reference_cost"]["cost_per_optional_predictor_group"] != 1:
        parser.error("This stability check uses unit acquisition costs.")

    columns = ["split", "fold", "intent", "voted", *(c for cols in groups.values() for c in cols)]
    data = pd.read_csv(root / plan["data"], usecols=columns)
    train = data.loc[data["split"].eq("train")].copy()
    if (len(train) != plan["training_rows"] or set(train["fold"]) != set(range(5))
            or train.isna().any().any() or set(train["voted"]) != {0, 1}):
        raise ValueError("Training split differs from the frozen evaluation plan.")
    train["intent"] = train["intent"].astype("category")
    fingerprint = hashlib.sha256(pd.util.hash_pandas_object(train).to_numpy().tobytes()).hexdigest()
    manifest = {"training_hash": fingerprint, "groups": groups, "max_budget": max_budget,
                "tolerance": tolerance, "inner_folds": 3, "inner_seed": "outer fold ID"}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta = args.output_dir / "run-settings.json"
        if meta.exists() and json.loads(meta.read_text()) != manifest:
            raise ValueError("Use a new output directory when changing inputs or run settings.")
        atomic_write(meta, json.dumps(manifest, indent=2))
        for fold in sorted(set(args.outer_fold)):
            folder = args.output_dir / f"outer-{fold}"
            result = folder / "result.json"
            if not result.exists():
                row = outer_search(train, groups, fold, max_budget, tolerance, args.workers, folder)
                atomic_write(result, json.dumps(row, indent=2))
            rows = [json.loads(path.read_text()) for path in sorted(args.output_dir.glob("outer-*/result.json"))]
            summary = pd.DataFrame(rows)
            atomic_write(args.output_dir / "outer-results.csv", summary.to_csv(index=False))
            frequency = {
                group: sum(group in row["selected_predictors"].split(" + ") for row in rows)
                for group in groups
            }
            counts = pd.DataFrame({"predictor_group": list(frequency), "selected_folds": list(frequency.values()),
                                   "completed_outer_folds": len(rows)})
            atomic_write(args.output_dir / "predictor-frequency.csv", counts.to_csv(index=False))
            print(f"Completed outer fold {fold}; {len(rows)} outer fold(s) saved.", flush=True)


if __name__ == "__main__":
    main()
