# Team submission

- **Team name:** FILL IN
- **Members (name, GitHub handle, college):**
-   Inika Agrawal, inika8002, FILL IN
- **Commit SHA you are submitting:** FILL IN AFTER PUSH

## Approach
HAR-style linear regression on log Garman-Klass variance, trained on all stocks together.
Clues: log average variance over the last 1, 5, 22, 66 and 250 trading days, the ratio of
5-day to 60-day average volume, and the number of weekdays left in the month.
A constant QLIKE "nudge" is learned from training residuals, ln(mean(exp(residual))),
and added to every forecast, because QLIKE penalises under-forecasting more.
Each clue was kept only if it improved QLIKE on four separate 20-week validation windows.

## Validation
`python challenge/evaluate.py --mode validate`: QLIKE 0.161 (coverage 100%, valid YES),
with the model trained using `python -m submission.train --end 2026-01-07`.

## Reproducing training
`python -m submission.train` (all public data, a few seconds on a laptop CPU, no randomness).

## Declarations
- [x] I used only the provided training data (no external data, no data after 2026-06-09).
- [x] `predict()` runs offline on CPU within the time limit.
