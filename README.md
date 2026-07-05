# Kaggle Playground Series S4E5 -- Flood Prediction

This solution was created by [auto-model-trainer](https://github.com/Hook12aaa/auto-model-trainer), a Claude Code plugin for autonomous ML training. The system explored 4 architecture classes (`linear`, `xgboost`, `lightgbm`, `catboost`) across 8 experiments and converged on a Caruana greedy ensemble of the strongest gradient-boosting variants.

Gradient boosting cleared the Ridge baseline by roughly 2.3% R2, and within the GBM classes the signal saturated near 0.8687 -- the top six variants landed within 0.0002 of one another. The final ensemble extracted only a marginal gain by exploiting implementation diversity across CatBoost, LightGBM, and XGBoost rather than architectural diversity.

## Competition

Regression predicting `FloodProbability`, a continuous value in [0, 1], scored on R2 (maximize). The dataset contains 1,117,957 training rows and 745,305 test rows with 20 flood-risk factor scores plus an id column.

Competition: https://www.kaggle.com/competitions/playground-series-s4e5

## Results

**Ensemble CV R2: 0.86890**

| Experiment | Model | Class | CV R2 |
|---|---|---|---|
| **exp_006** | **CatBoost (deep)** | **catboost** | **0.868738** |
| exp_002 | LightGBM | lightgbm | 0.868724 |
| exp_007 | XGBoost (tuned) | xgboost | 0.868662 |
| exp_001 | XGBoost | xgboost | 0.868644 |
| exp_005 | LightGBM (tuned) | lightgbm | 0.868615 |
| exp_003 | CatBoost | catboost | 0.868562 |
| exp_004 | XGBoost (deep) | xgboost | 0.866684 |
| exp_000 | Ridge | linear | 0.845672 |

The Caruana ensemble scored 0.868896 in CV, a +0.00016 lift over the best single model, weighting CatBoost and LightGBM at 33% each and LightGBM (tuned) and XGBoost at 17% each.

## Project Structure

```
.
├── objective.yaml     # task, metric, and submission spec
├── submission.csv     # final ensemble predictions (745,305 rows)
├── final-report.md    # full evidence trail and findings
└── README.md
```

## Usage

```
/auto-train objective.yaml
```

The plugin runs the full pipeline in one autonomous pass: data validation, feature engineering, baseline, experiment-tree exploration, convergence detection, Caruana ensembling, and final reporting with a generated Kaggle submission.

Plugin: https://github.com/Hook12aaa/auto-model-trainer
