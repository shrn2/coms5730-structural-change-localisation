"""In-fold correction of day-to-day (environmental/operational) offsets.

Model, fitted on the training mass states only (state means, one row per state):

    x_s = c_day(s) + a_pos(s) * m_s + b_pos(s) * m_s**2 + e_s

The mass effect has no intercept (it vanishes at m = 0), so the day offsets c_day are identified even
though day and position are correlated in this dataset. transform() subtracts c_day from every sample of
that day (train and test); it uses only the day of a test sample, never its position or mass.
Plain per-day mean-centring is deliberately NOT used: day 2 contains only 40 and 60 cm, so centring it
would remove genuine position information.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


class DriftCorrector:
    def __init__(self, cols):
        self.cols = list(cols)

    def _design(self, g):
        X = np.zeros((len(g), len(self.days_) + 2 * len(self.pos_)))
        for i, (d, p, m) in enumerate(zip(g['day'], g['position_cm'], g['mass_g'])):
            X[i, self.days_.index(d)] = 1.0
            j = len(self.days_) + 2 * self.pos_.index(p)
            X[i, j], X[i, j + 1] = m, m * m
        return X

    def fit(self, df: pd.DataFrame):
        tr = df[df['is_reference'] == 0]
        agg = {c: 'mean' for c in self.cols}
        agg.update({'day': 'first', 'position_cm': 'first', 'mass_g': 'first'})
        g = tr.groupby('state_id').agg(agg)
        self.days_ = sorted(g['day'].unique())
        self.pos_ = sorted(g['position_cm'].unique())
        X = self._design(g)
        Y = g[self.cols].to_numpy(float)
        med = np.nanmedian(Y, axis=0)
        Y = np.where(np.isfinite(Y), Y, np.where(np.isfinite(med), med, 0.0))
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
        self.coef_ = coef
        self.offsets_ = pd.DataFrame(coef[:len(self.days_)], index=self.days_, columns=self.cols)
        resid = Y - X @ coef
        self.resid_sd_ = pd.Series(resid.std(axis=0, ddof=1), index=self.cols)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        off = self.offsets_.reindex(df['day'].to_numpy()).fillna(0.0).to_numpy()
        out[self.cols] = df[self.cols].to_numpy(float) - off
        return out
