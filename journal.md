Keeping logs of mistakes I made and my thought proccess while I was coding. I'll log each time I hit a milestone or write a commit.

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