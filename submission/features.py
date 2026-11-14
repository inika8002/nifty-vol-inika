"""Features (clues) for the volatility model. The SAME code runs in train.py and predict.py.

Clues (all computed only from data up to the origin):
  f1, f5, f22   log of average Garman-Klass variance over the last 1, 5, 22 days  (HAR baseline)
  f66, f250     log of average variance over the last ~quarter and ~year           (long memory / normal level)
  vol_ratio     log(5-day average volume / 60-day average volume)                   (unusual activity)
  to_month_end  weekdays left until month end                                       (F&O / month-end calendar effect)
"""
import numpy as np
import pandas as pd

from challenge.metrics import daily_variance_matrix

EPS = 1e-6
NAMES = ["f1", "f5", "f22", "f66", "f250", "vol_ratio", "to_month_end"]
HISTORY_DAYS = 300          # predict() looks back this many dates (f250 needs ~250)


def volume_matrix(panel: pd.DataFrame) -> pd.DataFrame:
    """dates x tickers matrix of traded volume."""
    return panel.pivot_table(index="Date", columns="Ticker", values="Volume", aggfunc="last")


def feature_matrices(V: pd.DataFrame, Vol: pd.DataFrame) -> dict:
    """V: dates x tickers GK variance; Vol: volume aligned to V -> dict of feature matrices (same shape)."""
    avg = lambda n, mp: V.rolling(n, min_periods=mp).mean()
    F = {"f1": np.log(V + EPS), "f5": np.log(avg(5, 3) + EPS), "f22": np.log(avg(22, 10) + EPS),
         "f66": np.log(avg(66, 30) + EPS), "f250": np.log(avg(250, 60) + EPS)}
    Vol = Vol.reindex(index=V.index, columns=V.columns)
    v5 = Vol.rolling(5, min_periods=3).mean()
    v60 = Vol.rolling(60, min_periods=20).mean()
    F["vol_ratio"] = np.log((v5 + 1.0) / (v60 + 1.0))
    # weekdays left in the month: known in advance from the calendar, no future prices needed
    left = np.array([len(pd.bdate_range(d, d + pd.offsets.MonthEnd(0))) - 1 for d in V.index], dtype=float)
    F["to_month_end"] = pd.DataFrame(np.tile(left[:, None], (1, V.shape[1])), index=V.index, columns=V.columns)
    return F


def features_at_origin(history: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """One row per ticker that has a bar on `origin`; one column per clue (NaN if not computable)."""
    present = history.loc[history["Date"] == origin, "Ticker"].unique()
    recent_dates = np.sort(history["Date"].unique())[-HISTORY_DAYS:]
    recent = history[history["Date"].isin(recent_dates)]
    V = daily_variance_matrix(recent)
    F = feature_matrices(V, volume_matrix(recent))
    out = pd.DataFrame({k: F[k].loc[origin] for k in NAMES})
    return out.reindex(present)
