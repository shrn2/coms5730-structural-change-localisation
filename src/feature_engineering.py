from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import signal, stats

EPS = 1e-12


def iter_windows(x, fs, window_seconds=10.0, overlap=0.5):
    n = int(round(window_seconds * fs))
    hop = max(1, int(round(n * (1.0 - overlap))))
    for start in range(0, max(0, len(x) - n + 1), hop):
        yield start, x[start:start+n]


def _spectral_entropy(psd):
    p = psd / (np.sum(psd) + EPS)
    return -np.sum(p * np.log(p + EPS))


def sensor_features(x, fs, fmin=0.5, fmax=150.0, n_peaks=5):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    x0 = x - np.mean(x)
    rms = np.sqrt(np.mean(x0**2))
    peak = np.max(np.abs(x0))
    f, pxx = signal.welch(x0, fs=fs, nperseg=min(2048, len(x0)), detrend='constant', scaling='density')
    mask = (f >= fmin) & (f <= min(fmax, fs/2))
    fb, pb = f[mask], pxx[mask]
    if len(fb) == 0:
        fb, pb = f, pxx
    total_power = np.trapz(pb, fb) if len(fb) > 1 else float(np.sum(pb))
    centroid = np.sum(fb * pb) / (np.sum(pb) + EPS)
    bandwidth = np.sqrt(np.sum(((fb-centroid)**2) * pb) / (np.sum(pb)+EPS))
    peak_idx, _ = signal.find_peaks(pb)
    order = peak_idx[np.argsort(pb[peak_idx])[::-1]] if len(peak_idx) else np.array([], dtype=int)
    out = {
        'mean': float(np.mean(x)),
        'std': float(np.std(x0, ddof=1)),
        'rms': float(rms),
        'peak_abs': float(peak),
        'peak_to_peak': float(np.ptp(x0)),
        'crest_factor': float(peak/(rms+EPS)),
        'skew': float(stats.skew(x0, bias=False, nan_policy='omit')),
        'kurtosis': float(stats.kurtosis(x0, fisher=True, bias=False, nan_policy='omit')),
        'spectral_centroid_hz': float(centroid),
        'spectral_bandwidth_hz': float(bandwidth),
        'spectral_entropy': float(_spectral_entropy(pb)),
        'bandpower': float(total_power),
    }
    for i in range(n_peaks):
        if i < len(order):
            j = order[i]
            out[f'peak{i+1}_freq_hz'] = float(fb[j])
            out[f'peak{i+1}_psd'] = float(pb[j])
        else:
            out[f'peak{i+1}_freq_hz'] = np.nan
            out[f'peak{i+1}_psd'] = np.nan
    return out


def extract_window_features(window, fs, fmin=0.5, fmax=150.0):
    window = np.asarray(window, float)
    if window.ndim == 1:
        window = window[:, None]
    row = {}
    for ch in range(window.shape[1]):
        feats = sensor_features(window[:, ch], fs, fmin, fmax)
        for k, v in feats.items():
            row[f'acc{ch+1}_{k}'] = v
    if window.shape[1] >= 2:
        corr = np.corrcoef(window.T)
        for i in range(window.shape[1]):
            for j in range(i+1, window.shape[1]):
                row[f'corr_acc{i+1}_acc{j+1}'] = float(corr[i,j])
    rms1 = row.get('acc1_rms', np.nan)
    for ch in range(1, window.shape[1]):
        row[f'rms_ratio_acc{ch+1}_to_acc1'] = row.get(f'acc{ch+1}_rms', np.nan)/(rms1+EPS)
    return row


def build_feature_table(acc, state_meta, fs=600.0, window_seconds=10.0, overlap=0.5, fmin=0.5, fmax=150.0):
    rows = []
    for start, win in iter_windows(acc, fs, window_seconds, overlap):
        row = dict(state_meta)
        row['window_start_s'] = start/fs
        row['window_end_s'] = (start+len(win))/fs
        row.update(extract_window_features(win, fs, fmin, fmax))
        rows.append(row)
    return pd.DataFrame(rows)


def add_modal_features(feature_df, modal_csv=None):
    if modal_csv is None:
        return feature_df
    modal = pd.read_csv(modal_csv)
    return feature_df.merge(modal, on='state_id', how='left', validate='many_to_one')
