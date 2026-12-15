"""Explicit feature allow-lists (selected by name, never by 'all numeric columns')."""
from __future__ import annotations
import re

SENSORS = (1, 2, 3, 4)
TIME_STATS = ('mean', 'std', 'rms', 'peak_abs', 'peak_to_peak', 'crest_factor', 'skew', 'kurtosis')
SPECTRAL_STATS = ('spectral_centroid_hz', 'spectral_bandwidth_hz', 'spectral_entropy', 'bandpower') + \
    tuple(f'peak{i}_{q}' for i in range(1, 6) for q in ('freq_hz', 'psd'))
META_COLUMNS = ('state_id', 'day', 'position_cm', 'mass_g', 'is_reference', 'window_idx', 't_start_s', 'part')


def time_cols(cols, sensors=SENSORS):
    return [f'acc{s}_{t}' for s in sensors for t in TIME_STATS if f'acc{s}_{t}' in cols]


def spectral_cols(cols, sensors=SENSORS):
    return [f'acc{s}_{t}' for s in sensors for t in SPECTRAL_STATS if f'acc{s}_{t}' in cols]


def cross_cols(cols, sensors=SENSORS):
    out = [f'corr_acc{i}_acc{j}' for i in sensors for j in sensors if i < j and f'corr_acc{i}_acc{j}' in cols]
    if 1 in sensors:
        out += [f'rms_ratio_acc{j}_to_acc1' for j in sensors if j != 1 and f'rms_ratio_acc{j}_to_acc1' in cols]
    return out


def generic_cols(cols, sensors=SENSORS):
    """The proposal's 'combined' set: time-domain + spectral + cross-sensor features."""
    return time_cols(cols, sensors) + spectral_cols(cols, sensors) + cross_cols(cols, sensors)


def fdd_abs_cols(cols, prefix='fdd', with_state_f1=True):
    pat = re.compile(rf'^{prefix}_(f\d|zeta\d|phi\d_acc\d)$')
    out = [c for c in cols if pat.match(c)]
    if with_state_f1 and 'state_f1' in cols:
        out.append('state_f1')
    return out


def fdd_rel_cols(cols, prefix='fdd'):
    pat = re.compile(rf'^{prefix}_rel_(df\d|dzeta\d|mac\d|dphi\d_acc\d)$')
    return [c for c in cols if pat.match(c)]


def fdd_shift_cols(cols, prefix='fdd'):
    """Relative frequency shifts only (one per mode)."""
    return sorted([c for c in cols if re.match(rf'^{prefix}_rel_df\d$', c)])


def fdd_dir_cols(cols, prefix='fdd'):
    return sorted([c for c in cols if re.match(rf'^{prefix}_dir_df\d$', c)])
