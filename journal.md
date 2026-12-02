Keeping logs of mistakes I made and my thought proccess while I was coding. I'll log each time I hit a milestone or write a commit. Forgive the bad formatting, these have been typed in a rush.

# Imports, Constants and Boolean Helper (features.py)
As of now 'features.py' is just a standalone preprocessing module. It doesn't train models, save files, or read CSVs on its own.

I've just gotten to the point of importing libraries and defining column lists from the Hour Detective schema and my inspection of the train.csv. Seperated target/leakage/ID columns so features stay clean on both train and test, grouped RIGOR_BOOL_COLS for engineering_rigor_score, normalised BOOL_LIKE_COLS (including object columns with NaNs) into 1.0/0.0/NaN, and centralised CATEGORICAL_COLS for consistent model-family formatting.

I created a private helper that takes a column (pd.Series), converts true booleans directly to 'float', maps common boolean/string/int representations (True/False, "True"/"False", "true"/"false", 1/0) to 1.0/0.0, and uses pd.to_numeric(..., errors="coerce") so any remaining NaN or weird value becomes NaN instead of crashing.

## I made plenty of mistakes. Here's some I learnt from.

**Mistake 1 — Forgetting hours_bucket in TARGET_AND_LEAK_COLS:**
- *What happens if you forget it:* If hours_bucket stays in X, your model gets direct target information during training and crashes on test.csv where those columns don't exist. I made a mistake like this in a previous project, so I caught it fast.

**Mistake 2: Using .astype(float) directly on a series containing "True"/"False" strings without mapping first:**
- *What I found out happens if you do that:* pd.Series(["True", "False"]).astype(float) raises a ValueError because Python/pandas doesn't parse "True" as a float directly.

**Mistake 3 — Using errors="raise" instead of errors="coerce" in pd.to_numeric:**
- *What happens if you do that:* If test.csv ever has an unexpected string token in a boolean-like column, "raise" stops the whole script, whereas "coerce" turns unparseable entries into NaN so you can handle missingness safely.

Learnt a lot while doing this—it also took too much time.

# Create function engineer_features(df) (features.py)

The big idea behind this function is turning raw repo, site and asset counts into signals that seperate sustained building from big dumps, churn or missing data:
1. **Protect the input and strip unsafe columns first:** Copy df so you don't mutate caller data, drop project_id plus any target/bucket columns that exist, and convert BOOL_LIKE_COLS to 0.0/1.0/NaN before doing arithmetic.
2. **Normalise raw totals into rates and densities:** Raw numbers like lines_added_total or num_commits favor big repos or long spans. Dividing by active_commit_days + 1.0, num_commits + 1.0, project_span_days + 1.0 or num_source_files + 1.0 shows pace and concentration while + 1.0 keeps zero denominators safe.
3. **Sperate genuine effort from churn or dumps:** A huge lines_added_total with tiny lines_of_code hints at heavy churn/rewrites (code_survival_ratio), high pct_code_in_first_commit suggests a one-shot dump rather than non_first_commit_loc, and pct_generic_commit_msgs seperates meaningful_commits from "fix"/"wip" spam.
4. **Summarize polish and missingness explicitly:** Combining media files, mb_per_media_file, and the 8-flag engineering_rigor_core captures project completeness, while explicit no_git_history, no_live_site, and no_readme flags let tree models split directly on missingness—followed by inf cleanup and "MISSING" string filling on categoricals.

I was gonna write the mistakes made and lessons learnt–but I'm running out of time.

# Create function prepare_for_model_family() (features.py)

I think this will be the last minor function journal log thing. As I don't have much time and I need to code more, this might even be the last log, I don't know.

In simple words, I added this function to format the engineered feature table per model family ('lgb', 'xgb', 'catboost') while p4eserving a fixed feature_order across train, CV and test inference. Cast categoricals to category for LightGBM/XGBoost and string/'MISSING' for CatBoost, returning both X and cat_cols.

# Imports, constants, inverse-transform + clipping, RMSLE metric helper, and ensemble weight optimizer (train.py)

I've decided to write short instead of not write at all.

I set up imports, constants (MAX_HOURS = 140.7, N_SPLITS = 5,
SEED = 42, data/train.csv, models/), and postprocessing/evaluation helpers. Trained
models predict np.log1p(hours_spent), so postprocess_predictions() converts back via np.expm1() and clips to [0.0, 140.7] before compute_rmsle() evaluates
root_mean_squared_log_error. Added find_best_weights() using SLSQP with [0.0, 1.0]
bounds and sum-to-one constraint to find non-negative ensemble weights on OOF log-
predictions, falling back to equal weights if optimization does not converge.

Hope that makes sense.

# Stratified 5-Fold Training Loop & Model Saving (train.py)

Implemented the 5-fold stratified training loop (seed=42, stratified on hours_bucket) over np.log1p(hours_spent) using idntical fold indices for LightGBM, CatBoost, and XGBoost. Prepared model-family feature matrices outside the fold loop, sliced per fold with .iloc, recorded out-of-fold log-predictions and averaged feature importances across folds, and saved each fold's model artifacts to models/ (lgb_fold{k}.txt, cat_fold{k}.cbm, xgb_fold{k}.json).

# Evaluation, Ensembling, Feature Importance & Metadata

Completed main() after the 5-fold training loop and added the __main__ guard. Evaluated out-of-fold RMSLE for LightGBM, CatBoost, and XGBoost on original hours_spent scale (via expm1 + [0.0, 140.7] clipping), optimized non-negative blend weights summing to 1.0 on OOF log-predictions, and printed individual and ensemble RMSLE scores. Normalized per-model feature importances to a [0, 1] shar before computing the weighted average and printing the top 20 features, then saved weights, OOF scores, feature_columns, and catboost_cat_cols to models/metadata json.