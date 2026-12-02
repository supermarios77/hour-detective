# hour detective

5-fold gradient boosting ensemble with LightGBM, CatBoost, and XGBoost to predict real `hours_spent` from repo commits, code size, active days, readme/media signals, and live site metadata. trained on `log1p(hours_spent)` to directly optimize RMSLE.

## results

* 5-fold OOF RMSLE: `0.65727`
* ensemble weights: CatBoost `0.476`, XGBoost `0.283`, LightGBM `0.241`
* converts back with `expm1` and clips predictions to `[0.0, 140.7]`

## repo files

```text
.
├── predict.py      # reads test.csv next to it and writes predictions.csv
├── train.py        # runs 5-fold CV, finds blend weights, saves models
├── features.py     # feature engineering and model prep
└── models/         # saved fold models (.txt, .cbm, .json) + metadata.json

```

## how it works

* `features.py` builds numeric, bool/missingness, and categorical features from commit history, post-initial-commit changes like `non_first_commit_loc`, active day ratios, readme/description counts, and live link or media flags
* `train.py` runs 5-fold stratified CV on `log1p(hours_spent)`, tunes blend weights on out-of-fold preds, and writes `models/metadata.json` and the fold models
* `predict.py` loads `models/` and `metadata.json`, runs inference on `test.csv` next to `predict.py`, blends the three model families, and outputs `predictions.csv` (`project_id,hours_spent`)

## running it

```bash
python3 predict.py

```

training:

```bash
python3 train.py

```

## runtime stuff

* runs offline on CPU with pre-trained models in `models/` to stay well inside the 10 min and 2 GB limit
* made for Python 3.13 with `numpy`, `pandas`, `scikit-learn`, `lightgbm`, `catboost`, and `xgboost`