"""Same-day reference baselines and reference-relative modal features.

Every day has one reference recording. Its windows were split in time when features were built:
part == 'first' windows define the baseline of that day and are never used as samples;
part == 'second' windows are held-out reference samples. The baseline uses no information about the
mass states, so computing it once per analysis is identical to recomputing it inside every fold.
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd


def _modes(cols, prefix):
    return sorted({int(m.group(1)) for c in cols for m in [re.match(rf'^{prefix}_f(\d)$', c)] if m})


def _baseline_shape(V):
    V = V[np.isfinite(V).all(axis=1)]
    if len(V) == 0:
        return None
    ref = V[0]
    V = V * np.sign(V @ ref + 1e-12)[:, None]
    b = V.mean(axis=0)
    return b / np.linalg.norm(b)


def add_reference_relative(df: pd.DataFrame, prefix: str = 'fdd', baseline_part: str = 'first',
                           day_map: dict | None = None, with_state_f1: bool = True) -> pd.DataFrame:
    """Return the sample rows of ``df`` with reference-relative columns added.

    Added columns (k = mode number):
      {prefix}_rel_df{k}       100 * (f_k / f_k,ref - 1)       [%]
      {prefix}_rel_dzeta{k}    zeta_k - zeta_k,ref
      {prefix}_rel_mac{k}      MAC between the mode shape and the reference shape
      {prefix}_rel_dphi{k}_accj  sign-aligned unit mode-shape component minus reference component
      {prefix}_rel_df1         state-level mode 1 shift (only for the 4-sensor set)
    day_map: {day: baseline_day} references a day's samples to another day's baseline
             (used only as a cross-day negative control).
    """
    if baseline_part == 'any':           # whole reference recording (localisation task)
        is_base = df['is_reference'] == 1
    else:                                # first half only; second half stays as held-out samples
        is_base = (df['is_reference'] == 1) & (df['part'] == baseline_part)
    base, out = df[is_base], df[~is_base].copy()
    bday = out['day'].map(day_map).to_numpy() if day_map else out['day'].to_numpy()
    new = {}
    for k in _modes(df.columns, prefix):
        fb = base.groupby('day')[f'{prefix}_f{k}'].mean()
        new[f'{prefix}_rel_df{k}'] = 100.0 * (out[f'{prefix}_f{k}'].to_numpy() / fb.reindex(bday).to_numpy() - 1.0)
        zb = base.groupby('day')[f'{prefix}_zeta{k}'].median()
        new[f'{prefix}_rel_dzeta{k}'] = out[f'{prefix}_zeta{k}'].to_numpy() - zb.reindex(bday).to_numpy()
        phi_cols = sorted(c for c in df.columns if re.match(rf'^{prefix}_phi{k}_acc\d$', c))
        if phi_cols:
            shapes = {d: _baseline_shape(g[phi_cols].to_numpy(float)) for d, g in base.groupby('day')}
            B = np.vstack([shapes[d] for d in bday])
            V = out[phi_cols].to_numpy(float)
            dot = np.sum(V * B, axis=1)
            new[f'{prefix}_rel_mac{k}'] = dot ** 2 / (np.sum(V * V, axis=1) * np.sum(B * B, axis=1))
            aligned = V * np.sign(dot + 1e-12)[:, None]
            for j, c in enumerate(phi_cols):
                new[f'{prefix}_rel_dphi{k}_{c.split("_")[-1]}'] = aligned[:, j] - B[:, j]
    if with_state_f1 and 'state_f1' in df.columns:
        fb = base.groupby('day')['state_f1'].mean()
        new[f'{prefix}_rel_df1'] = 100.0 * (out['state_f1'].to_numpy() / fb.reindex(bday).to_numpy() - 1.0)
    out = out.reset_index(drop=True)
    return pd.concat([out, pd.DataFrame(new)], axis=1)


def add_direction(df: pd.DataFrame, shift_cols: list[str], prefix: str = 'fdd') -> pd.DataFrame:
    """Unit-normalised shift vector (frequency-ratio principle): encodes where, not how much."""
    S = df[shift_cols].to_numpy(float)
    S = np.where(np.isfinite(S), S, 0.0)
    norm = np.linalg.norm(S, axis=1, keepdims=True)
    D = S / np.where(norm > 0, norm, 1.0)
    out = df.copy()
    for j, c in enumerate(shift_cols):
        out[c.replace('_rel_df', '_dir_df')] = D[:, j]
    return out
