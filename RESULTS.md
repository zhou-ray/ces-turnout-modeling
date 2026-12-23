# Results and limitations

## Model comparison

With age, family income, and 2020 voting history as additional predictors, pooled regression achieved validation log loss 0.24748 with nine estimated parameters. The separate regressions achieved 0.24674 with 25 parameters. AIC favored the separate regressions (12,719.2 vs. 12,750.4), while BIC favored pooled regression (12,823.8 vs. 12,923.1). [Comparison plot](figures/report/01-model-comparison.png)

## Held-out turnout prediction

We used 25,738 training respondents to select predictor sets for pooled logistic regression. Under the equal-cost reference, each optional predictor group cost one unit and stated voting intention was available at zero additional cost. The selection rule chose the lowest budget within 0.003 cross-validated log loss of the best model found through budget 10. Budget 7 was the first to meet that criterion. We froze the intention-only baseline and the budget-7 and budget-10 predictor sets before evaluating them on 6,435 held-out respondents. [Frozen plan](final-evaluation-plan.json)

| Test analysis | Intention only | Budget 7 | Budget 10 | Extra log loss at budget 7 |
|---|---:|---:|---:|---:|
| Unweighted primary | 0.26292 | 0.24909 | 0.24774 | 0.00135 |
| Fitted and scored with `vvweight` | 0.26724 | 0.24940 | 0.24919 | 0.00021 |

The frozen budget-7 model reduced unweighted test log loss by 0.01383 from the intention-only baseline. Its gap to budget 10 was 0.00135, within the prespecified 0.003 tolerance. Budget 7 captured 91.1% of the improvement over intention alone with 30% fewer optional groups under equal costs. The weighted sensitivity check used the same predictor sets and yielded a smaller gap. [Test results](results/final-evaluation/test-contrasts.csv)

The unweighted performance gap varied by intention group. Budget 7 had 0.00704 higher log loss than budget 10 among respondents who planned to vote before November 5 (383 respondents) and 0.00374 higher log loss among those who said “Probably” (293 respondents). Among the 119 respondents who said “No,” intention alone had the lowest log loss of the three models. These descriptive subgroup estimates are based on smaller samples. [Test results by intention](results/final-evaluation/test-log-loss.csv)

## Budget and price sensitivity

The exhaustive search evaluated 58,651 predictor combinations across budgets 0–10. Across all three hypothetical cost schedules, every additional unit after budget 7 reduced cross-validated log loss by less than 0.001. The equal-cost budget-7 winner uses family income, 2020 voting history, race/ethnicity, marital status, education, homeownership, and employment. At fixed budget 7, 22 of 42 hypothetical price increases left the selected set unchanged. Tripling the price of 2020 voting history raised the best achievable log loss by 0.00123. Tripling the price of every socioeconomic and household predictor raised it by 0.00293, the largest increase in the price study. [Budget curve](results/budget-10/budget-level-off.png) · [Price sensitivity](results/sensitivity-budget-7/price-sensitivity.png)

## Stability of the selection procedure

In five nested validation rounds within the original training set, each search used three inner folds to select a budget and its predictors. The selected model and the budget-10 reference were then compared on that round’s outer fold. The rule selected budget 6 three times and budget 7 twice. Family income and 2020 voting history were selected in all five rounds. The selected lower-budget model stayed within 0.003 of the budget-10 reference on one outer fold, with a respondent-weighted mean gap of 0.00408. Across these training splits, the selected budgets clustered at 6–7 and the performance gap varied. [Stability chart](results/nested-budget-stability/stability-overview.png) · [Outer-fold results](results/nested-budget-stability/outer-results.csv)

## Additional checks

The paired bootstrap resampled respondents’ paired out-of-fold predictions 10,000 times with the selected models fixed. The overall gap was 0.00229, the middle 95% of resampled gaps ran from 0.00128 to 0.00330, and 91.5% fell within 0.003. This measures variation in who gets scored, while the nested study repeats selection. [Bootstrap results](results/bootstrap-validation/paired-bootstrap.csv)

Under budget 7, tripling 2020 voting history’s price raised validation log loss by 0.00983 for “No” and 0.00930 for “Probably.” Tripling all socioeconomic and household prices raised it by 0.01614 for “Probably.” These comparisons use the same five training folds. [Price changes by intention](results/sensitivity-budget-7/price-shock-by-intention.csv)

## Limitations

- **Population.** The analysis covers 2024 CES respondents matched to voter records who had not already voted when surveyed. The findings apply to that restricted sample.
- **Costs.** Equal costs approximate similar effort per optional survey measure. The price scenarios represent hypothetical collection costs. Budget 7 means seven optional predictor groups under the reference schedule.
- **Weighting.** The primary search and evaluation are unweighted. The `vvweight` test result reflects refitting and scoring the frozen predictor sets. An exhaustive search with the weighted objective could select a different set.
- **Stability.** The held-out result evaluates the frozen budget-7 model. The nested comparison evaluates the selection procedure with smaller training samples from the same CES data. Its estimates describe variation across five outer folds.
