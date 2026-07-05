# Auto-Trainer Final Report — Flood Prediction

## Objective
- **Task**: Regression (FloodProbability, continuous [0, 1])
- **Metric**: R2 (maximize)
- **Dataset**: 1,117,957 train / 745,305 test rows, 20 features + id

## Feature Engineering
Row-wise aggregates and interactions added on top of the 20 base risk factors:
- Distributional statistics (sum, mean, std, min, max, range, median, skew, kurtosis)
- Threshold counts (values above 5, above 8, zero counts) and sum of squares
- Domain groupings (nature, human, infrastructure, governance) with cross-group products and differences
- All pairwise feature products (190 interactions)

## Experiment Tree (8 experiments, 4 architecture classes)

| Exp | Model | Class | CV R2 | Status |
|-----|-------|-------|-------|--------|
| exp_006 | CatBoost (deep) | catboost | **0.868738** | BEST SINGLE |
| exp_002 | LightGBM | lightgbm | 0.868724 | ACCEPTED |
| exp_007 | XGBoost (tuned) | xgboost | 0.868662 | ACCEPTED |
| exp_001 | XGBoost | xgboost | 0.868644 | ACCEPTED |
| exp_005 | LightGBM (tuned) | lightgbm | 0.868615 | ACCEPTED |
| exp_003 | CatBoost | catboost | 0.868562 | ACCEPTED |
| exp_004 | XGBoost (deep) | xgboost | 0.866684 | ACCEPTED |
| exp_000 | Ridge | linear | 0.845672 | BASELINE |

## Convergence
- **Status**: CONVERGED
- **Classes explored**: 4 (linear, xgboost, lightgbm, catboost)
- **Pareto front**: Stable (exp_006)
- Gradient boosting saturated near 0.8687 CV R2 — the top six GBM variants land within 0.0002 of one another

## Ensemble
- **Method**: Caruana greedy forward selection on out-of-fold predictions
- **Selected models (6 slots)**: exp_006_catboost_deep, exp_002_lightgbm, exp_005_lgbm_tuned, exp_001_xgboost
- **Weights**: exp_006_catboost_deep 33%, exp_002_lightgbm 33%, exp_005_lgbm_tuned 17%, exp_001_xgboost 17%
- **Ensemble CV R2**: 0.868896 (+0.00016 over best single)
- The blend leverages implementation diversity across CatBoost, LightGBM, and XGBoost rather than architectural diversity

## Key Findings
1. Gradient boosting dominates the linear baseline by ~2.3% R2 (0.8687 vs 0.8457)
2. Tuning within GBM yields negligible improvement — the signal is saturated near 0.8687
3. Over-deepening hurts: exp_004 (XGBoost, depth 8) regressed to 0.8667, below its shallower sibling
4. The ensemble extracts a marginal lift by combining the three GBM implementations

## Submission
- File: `submission.csv` (745,305 rows)
- Format: id, FloodProbability (continuous)
