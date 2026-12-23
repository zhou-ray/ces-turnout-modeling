# Cost-Constrained Voter Turnout Prediction

A decision-modeling project using the 2024 Cooperative Election Study (CES). How much additional respondent information is worth collecting when stated voting intention is already available?

We combine logistic regression, exhaustive budget-constrained predictor selection, and out-of-sample evaluation to quantify the tradeoff between predictive performance and collection effort.

![Budget frontier and diminishing marginal returns](figures/report/02-budget-frontier.png)

## Results

| Frozen model | Optional predictor groups | Held-out log loss |
|---|---:|---:|
| Intention only | 0 | 0.26292 |
| Budget 7 | 7 | **0.24909** |
| Budget 10 | 10 | 0.24774 |

**Budget 7 captured 91.1% of budget 10's improvement over intention alone, using 30% fewer optional predictor groups under equal costs.** It reduced held-out log loss by 0.01383 relative to intention alone. The gap to budget 10 was 0.00135.

### Model comparison

Adding age, family income, and 2020 voting history improved prediction under both model specifications.

| Model | Parameters | Validation log loss | AIC | BIC |
|---|---:|---:|---:|---:|
| Intention only | 5 | 0.26296 | 13,545.9 | 13,586.7 |
| Pooled | 9 | 0.24748 | 12,750.4 | **12,823.8** |
| Separate by intention | 25 | **0.24674** | **12,719.2** | 12,923.1 |

Pooled regression achieved nearly the same predictive performance with fewer parameters and the lowest BIC, motivating its use in the exhaustive search.

### Cost sensitivity

At budget 7, doubling or tripling predictor prices changed the optimal set in 20 of 42 scenarios. While income ranked first when evaluated individually, 2020 voting history was harder to replace within the optimized combination.

| Price increase from 1 to 3 | Extra validation log loss |
|---|---:|
| Family income | 0.00031 |
| 2020 voting history | 0.00123 |
| Voting history and registration | 0.00199 |
| Socioeconomic and household predictors | 0.00293 |

![Price sensitivity at fixed budget seven](figures/report/04-price-sensitivity-compact.png)

### Robustness

- **Nested validation:** Selected budgets 6–7 across all five outer folds. Income and 2020 voting history appeared in every selected set. The mean outer performance gap was 0.00408, and one of five folds met the illustrative 0.003 tolerance.
- **Paired bootstrap:** Across 10,000 resamples of training-fold prediction losses, the middle 95% of budget-7 versus budget-10 gaps ranged from 0.00128 to 0.00330.
- **Survey weighting:** Refitting and scoring the frozen predictor sets with registered-voter weights narrowed the held-out gap from 0.00135 to 0.00021.

![Stability across nested validation folds](figures/report/05-nested-stability-compact.png)

## Approach

- **Modeling:** Compared baseline, pooled, and intention-specific logistic regressions. Selected pooled regression for the budget search.
- **Optimization:** Exhaustively evaluated 58,651 predictor combinations across budgets 0–10 under three hypothetical cost schedules, using five jointly stratified validation folds.
- **Sensitivity:** Re-optimized 42 individual and conceptual-group price scenarios. Voting history was harder to replace than family income, despite income's stronger standalone predictive value.
- **Evaluation:** Used 25,738 training respondents and 6,435 held-out respondents. Assessed stability with 10,000 paired bootstrap resamples, five outer nested-validation rounds, and survey-weighted fits.

![Predictor selection across budgets](figures/report/03-predictor-selection.png)

See [detailed results and limitations](RESULTS.md) and the [frozen evaluation plan](final-evaluation-plan.json). Costs are hypothetical collection units. The sample is restricted to matched voter-record respondents who had not voted when surveyed.

## Reproduce

Python 3.12 on macOS or Linux:

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

The repository includes aggregate scores, the predictor-column mapping, and saved outputs. The source survey is the [2024 CES Common Content release](https://doi.org/10.7910/DVN/X11EP6). Full model refitting requires the project's prepared `data/clean_modeling_data.csv` with the original train/test and fold assignments. Contact the project authors for that prepared input.

To reproduce the price sensitivity table and heatmap from the saved aggregate scores without respondent data:

~~~bash
python scripts/run_price_sensitivity.py data/clean_modeling_data.csv data/predictor_groups.json \
  --scores results/sensitivity-budget-7/subset-scores.csv --output-dir work/price-sensitivity
~~~

With the prepared input available:

~~~bash
python reproduce.py
python scripts/make_report_figures.py work/report-figures
~~~

This reruns the final evaluation, bootstrap, sensitivity and robustness checks, verifies the saved numerical outputs, and tests the search implementations through budget 2. For full exhaustive reruns:

~~~bash
python scripts/run_budget_search.py data/clean_modeling_data.csv data/predictor_groups.json \
  --max-budget 10 --workers 6 --output-dir work/budget-10
python scripts/run_price_sensitivity.py data/clean_modeling_data.csv data/predictor_groups.json \
  --workers 6 --output-dir work/full-price-sensitivity
python scripts/run_nested_budget_search.py final-evaluation-plan.json \
  --workers 6 --output-dir work/nested-budget-stability
~~~

The nested search supports resuming from its checkpoints.

## Project structure

| Path | Contents |
|---|---|
| `scripts/` | Model estimation, exhaustive search, validation, sensitivity, and figure generation |
| `data/predictor_groups.json` | Predictor-to-column mapping |
| `results/` | Aggregate tables, price-search cache, nested-selection summaries |
| `figures/report/` | Report-ready visualizations |
| `reproduce.py` | Reproduction and verification entry point |

## Contributions

Collaborative research project spanning data preparation, statistical modeling, experimental design, and evaluation. My primary contributions were the modeling implementation, constrained optimization, robustness analysis, and reproducibility tooling. Both collaborators contributed to the research design and communication of results.
