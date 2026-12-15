"""Task-specific sample tables and the feature specifications compared in the study."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from .cv import FeatureSpec
from .features import (cross_cols, fdd_abs_cols, fdd_dir_cols, fdd_rel_cols, fdd_shift_cols, generic_cols,
                       spectral_cols, time_cols)
from .physics import fe_shift_table
from .reference import add_reference_relative

FE_POSITIONS = np.arange(7, 121)
FE_MASSES = np.arange(0.0, 100.0 + 1e-9, 0.5)


def load_features(window_s: float = 30.0) -> pd.DataFrame:
    df = pd.read_csv(f'data/processed/features_w{int(window_s)}.csv')
    df['position_cm'] = pd.to_numeric(df['position_cm'], errors='coerce')
    return df


def task_b_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Localisation samples: the 34 mass states; baseline = the whole same-day reference recording."""
    rel = add_reference_relative(df, baseline_part='any')
    rel = rel[rel['is_reference'] == 0].reset_index(drop=True)
    rel['position_cm'] = rel['position_cm'].astype(int)
    return rel


def task_a_frame(df: pd.DataFrame, day_map: dict | None = None) -> pd.DataFrame:
    """Detection samples: all mass-state windows + second-half reference windows.
    The first half of each reference recording only defines that day's baseline. Mode 1 is excluded
    because its state-level estimate from a half recording is much noisier than from a full one."""
    rel = add_reference_relative(df, baseline_part='first', day_map=day_map, with_state_f1=False)
    return rel.reset_index(drop=True)


def _sensor_drift(c):
    return fdd_rel_cols(c)


SPECS_B = {
    'time (proposal)': FeatureSpec('time (proposal)', lambda c: time_cols(c) + cross_cols(c)),
    'spectral (proposal)': FeatureSpec('spectral (proposal)', spectral_cols),
    'generic (proposal)': FeatureSpec('generic (proposal)', generic_cols),
    'FDD absolute': FeatureSpec('FDD absolute', fdd_abs_cols),
    'FDD relative': FeatureSpec('FDD relative', fdd_rel_cols),
    'FDD relative + drift': FeatureSpec('FDD relative + drift', fdd_rel_cols, drift_cols=fdd_rel_cols),
    'FDD shift direction + drift': FeatureSpec('FDD shift direction + drift', fdd_dir_cols,
                                               drift_cols=fdd_shift_cols, direction=True),
    'generic + FDD relative + drift': FeatureSpec('generic + FDD relative + drift',
                                                  lambda c: generic_cols(c) + fdd_rel_cols(c), drift_cols=fdd_rel_cols),
}

SPECS_A = {
    'generic (proposal)': FeatureSpec('generic (proposal)', generic_cols),
    'FDD absolute': FeatureSpec('FDD absolute', lambda c: fdd_abs_cols(c, with_state_f1=False)),
    'FDD relative': FeatureSpec('FDD relative', fdd_rel_cols),
}


def published_frame(metadata: pd.DataFrame,
                    modal_mat='data/raw/CantileverBeam/Data/ModalProperties/LiveBeamModalData.mat') -> pd.DataFrame:
    """Relative shifts exactly as published in LiveBeamModalData.mat (modes 2-4), one row per table row.
    Columns pub_rel_df1/5/6 are NaN so that the frame can be fed to the same FE matcher (modes 1..6)."""
    from scipy.io import loadmat
    m = loadmat(modal_mat)
    A, R, C = m['mfFreqAna'], m['mfFreqRef'], m['mfMassCase']
    meta = metadata[metadata['is_reference'] == 0].copy()
    meta['position_cm'] = pd.to_numeric(meta['position_cm'])
    key = {(int(r.position_cm), float(r.mass_g)): r for r in meta.itertuples()}
    rows = []
    for a, r, (p, ms) in zip(A, R, C):
        if p == 0:
            continue
        s = key[(int(p), float(ms))]
        d = {'state_id': s.state_id, 'day': s.day, 'position_cm': int(p), 'mass_g': float(ms), 'is_reference': 0}
        for k in range(1, 7):
            d[f'pub_rel_df{k}'] = 100.0 * (a[k - 2] / r[k - 2] - 1.0) if k in (2, 3, 4) else np.nan
        rows.append(d)
    return pd.DataFrame(rows)


def fe_table(beam_mat='data/raw/CantileverBeam/Data/BeamData/LiveBeamData.mat',
             cache='data/interim/fe_shift_table.npz'):
    p = Path(cache)
    if p.exists():
        z = np.load(p)
        return z['table'], z['positions'], z['masses']
    table = fe_shift_table(beam_mat, FE_POSITIONS, FE_MASSES)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, table=table, positions=FE_POSITIONS, masses=FE_MASSES)
    return table, FE_POSITIONS, FE_MASSES
