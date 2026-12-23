"""Compare turnout logits on a common, already-cleaned analysis sample."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import log_loss
from sklearn.model_selection import PredefinedSplit, StratifiedKFold
from statsmodels.tools.sm_exceptions import PerfectSeparationError


def _design(train, validation, columns):
    """Build a treatment-coded design using only levels observed in training."""
    train_parts = [np.ones((len(train), 1))]
    validation_parts = [np.ones((len(validation), 1))]
    for column in columns:
        if pd.api.types.is_numeric_dtype(train[column]):
            train_parts.append(train[[column]].to_numpy(dtype=float))
            validation_parts.append(validation[[column]].to_numpy(dtype=float))
        else:
            levels = train[column].unique().tolist()
            val = pd.Categorical(validation[column], categories=levels)
            if (val.codes == -1).any():
                raise ValueError(f"Validation contains unseen levels in {column!r}.")
            train_parts.append(pd.get_dummies(
                pd.Categorical(train[column], categories=levels), drop_first=True
            ).to_numpy(dtype=float))
            validation_parts.append(pd.get_dummies(val, drop_first=True).to_numpy(dtype=float))
    return np.column_stack(train_parts), np.column_stack(validation_parts)


def _fit(train, validation, outcome, columns):
    if train[outcome].nunique() < 2:
        raise ValueError("Training data must contain both turnout outcomes.")
    x, x_val = _design(train, validation, columns)
    if not np.isfinite(x).all() or not np.isfinite(x_val).all():
        raise ValueError("Numeric predictors must be finite.")
    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError("Training design is rank deficient.")
    y = train[outcome].to_numpy(dtype=float)
    result = sm.Logit(y, x).fit(disp=False)
    if not result.mle_retvals["converged"] or not np.isfinite(result.llf):
        raise ValueError("Logistic regression did not converge to a finite fit.")
    if np.allclose(result.predict(x), y):
        raise PerfectSeparationError("Training outcomes are perfectly predicted.")
    return result.llf, len(result.params), result.predict(x_val)


def weighted_predict(train, test, outcome, columns, weight_column):
    """Fit a binomial model with normalized survey weights."""
    x_train, x_test = _design(train, test, columns)
    if not np.isfinite(x_train).all() or not np.isfinite(x_test).all():
        raise ValueError("Predictors must be finite.")
    if np.linalg.matrix_rank(x_train) != x_train.shape[1]:
        raise ValueError("Training design is rank deficient.")
    weights = train[weight_column].to_numpy(dtype=float)
    result = sm.GLM(
        train[outcome].to_numpy(), x_train, family=sm.families.Binomial(),
        freq_weights=weights / weights.mean(),
    ).fit()
    if not result.converged or not np.isfinite(result.params).all():
        raise ValueError("Weighted fit did not converge to finite coefficients.")
    return result.predict(x_test)


def _fit_models(train, validation, outcome, intention, predictors, context):
    for name, columns in (
        ("baseline", [intention]),
        ("pooled", [intention, *predictors]),
    ):
        try:
            yield name, *_fit(train, validation, outcome, columns)
        except (ValueError, np.linalg.LinAlgError, PerfectSeparationError) as exc:
            raise ValueError(f"{context}, {name}: {exc}") from exc

    likelihood, parameters = 0.0, 0
    probabilities = np.empty(len(validation))
    # Baseline encoding already checks that all validation groups occur in training.
    for level in pd.unique(train[intention]):
        mask = validation[intention].eq(level).to_numpy()
        try:
            ll, k, pred = _fit(
                train.loc[train[intention].eq(level)], validation.loc[mask], outcome, predictors
            )
        except (ValueError, np.linalg.LinAlgError, PerfectSeparationError) as exc:
            raise ValueError(f"{context}, separate model for intention {level!r}: {exc}") from exc
        likelihood += ll
        parameters += k
        probabilities[mask] = pred
    yield "separate", likelihood, parameters, probabilities


def compare_turnout_models(
    data, outcome, intention, predictors=(), *, random_state=42,
    include_intention_scores=False, fold_column=None,
):
    """Return (model_comparison, fold_scores) DataFrames for binary 0/1 turnout.

    With include_intention_scores=True, append a third DataFrame with pooled
    validation log loss and respondent counts by model and intention category.
    Specify fold_column to reuse assignments 0 through 4 on training rows.

    Intention is always categorical. Numeric predictors enter linearly.
    Use a nonnumeric or categorical dtype for categorical predictors.
    Missing values must be resolved upstream.
    """
    predictors = list(predictors)
    columns = [outcome, intention, *predictors]
    if len(set(columns)) != len(columns) or not data.columns.is_unique:
        raise ValueError("Outcome, intention, and predictor columns must be distinct and unambiguous.")
    sample = data.loc[:, columns].copy()
    if sample.isna().any().any():
        raise ValueError("Resolve missing values upstream to supply one common analysis sample.")
    if set(sample[outcome].unique()) != {0, 1}:
        raise ValueError("Turnout must contain both binary outcomes, encoded as 0 and 1.")
    sample[intention] = sample[intention].astype("category")

    if fold_column is not None:
        if fold_column in columns:
            raise ValueError("The fold column must be distinct from the modeling columns.")
        assignments = data[fold_column]
        if assignments.isna().any() or set(assignments.unique()) != set(range(5)):
            raise ValueError("Expected fold IDs 0 through 4 on training rows only.")
        splits = enumerate(PredefinedSplit(assignments.to_numpy(dtype=int)).split())
        stratification = "preassigned"
    else:
        strata = pd.MultiIndex.from_frame(sample[[intention, outcome]]).factorize()[0]
        if np.bincount(strata).min() >= 5:
            stratification = "intention and turnout"
        else:
            strata = sample[outcome].to_numpy(dtype=int)
            stratification = "turnout only"
            if np.bincount(strata).min() < 5:
                raise ValueError("Five-fold stratification requires at least five observations per turnout outcome.")
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        splits = enumerate(splitter.split(sample, strata), start=1)

    fold_rows = []
    intention_rows = []
    for fold, (train_idx, val_idx) in splits:
        train, val = sample.iloc[train_idx], sample.iloc[val_idx]
        y_val = val[outcome].to_numpy(dtype=int)
        groups = val[intention].groupby(val[intention], observed=True).indices if include_intention_scores else {}
        for model, _, _, pred in _fit_models(train, val, outcome, intention, predictors, f"fold {fold}"):
            fold_rows.append({
                "model": model,
                "fold": fold,
                "n_validation": len(val),
                "log_loss": log_loss(y_val, pred, labels=[0, 1]),
                "stratification": stratification,
            })
            for level, positions in groups.items():
                intention_rows.append({
                    "model": model,
                    "intention": level,
                    "n_validation": len(positions),
                    # Sum respondent losses to account for unequal group sizes across folds.
                    "total_loss": log_loss(
                        y_val[positions], pred[positions], labels=[0, 1], normalize=False
                    ),
                })
    fold_scores = pd.DataFrame(fold_rows)

    rows = []
    n = len(sample)
    for model, ll, k, _ in _fit_models(sample, sample, outcome, intention, predictors, "full sample"):
        scores = fold_scores.loc[fold_scores["model"].eq(model)]
        # Use total sample size and summed parameters for the separate models.
        rows.append({
            "model": model,
            "n_observations": n,
            "log_likelihood": ll,
            "n_parameters": k,
            "aic": 2 * k - 2 * ll,
            "bic": np.log(n) * k - 2 * ll,
            "cv_log_loss": np.average(scores["log_loss"], weights=scores["n_validation"]),
        })
    comparison = pd.DataFrame(rows)
    if include_intention_scores:
        intention_scores = (
            pd.DataFrame(intention_rows)
            .groupby(["model", "intention"], sort=False, as_index=False)
            .agg(n_validation=("n_validation", "sum"), total_loss=("total_loss", "sum"))
        )
        intention_scores["cv_log_loss"] = intention_scores.pop("total_loss") / intention_scores["n_validation"]
        return comparison, fold_scores, intention_scores
    return comparison, fold_scores


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    intention = np.repeat(["unlikely", "undecided", "likely"], 100)
    x = rng.normal(size=len(intention))
    logits = np.repeat([-1.0, 0.0, 1.0], 100) + 0.5 * x
    synthetic = pd.DataFrame({
        "turnout": rng.binomial(1, 1 / (1 + np.exp(-logits))),
        "intention": intention,
        "x": x,
        "group": rng.choice(["A", "B"], size=len(intention)),
    })
    comparison, folds, intention_scores = compare_turnout_models(
        synthetic, "turnout", "intention", ["x", "group"], include_intention_scores=True
    )
    print(comparison.to_string(index=False))
    print(folds.to_string(index=False))
    print(intention_scores.to_string(index=False))
