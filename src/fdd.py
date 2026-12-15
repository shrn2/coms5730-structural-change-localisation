"""Frequency Domain Decomposition (FDD) for output-only modal features.

For every analysis window the 4x4 cross-spectral density (CSD) matrix of the accelerometers is
estimated with Welch averaging and decomposed by SVD at each frequency line. Peaks of the first
singular value are natural frequencies; the first singular vector at a peak is the operational
mode shape at the sensors. Each peak is refined by fitting a single-degree-of-freedom (SDOF)
resonance to the log singular-value spectrum, which gives sub-bin frequency estimates and a
(resolution-limited) damping ratio.

Mode numbering follows the dataset's finite-element model (mode 1 ~3.6 Hz, mode 2 ~13.9 Hz, ...).
The search bands allow for the largest mass-induced drop (about -9 % for 50 g at the tip).
"""
from __future__ import annotations
import numpy as np
from scipy import signal, optimize

MODE_BANDS = {1: (3.0, 3.8), 2: (12.0, 14.4), 3: (30.0, 34.8), 4: (57.0, 65.5),
              5: (88.0, 106.0), 6: (148.0, 168.0)}
FIT_HALF_WIDTH = {1: 0.06, 2: 0.08, 3: 0.08, 4: 0.08, 5: 0.06, 6: 0.05}
WINDOW_MODES = (2, 3, 4, 5, 6)   # mode 1 is too weakly excited for 30 s windows (state level only)
MAINS_HZ = 50.0


def near_mains(f: np.ndarray, tol: float = 0.3) -> np.ndarray:
    """Frequency lines within +/- tol Hz of the 50 Hz mains frequency or its harmonics."""
    k = np.round(f / MAINS_HZ)
    return (k >= 1) & (np.abs(f - k * MAINS_HZ) < tol)


def csd_matrix(w: np.ndarray, fs: float, nperseg: int, nfft: int | None = None):
    """Welch CSD matrix, shape (n_freq, n_ch, n_ch), Hermitian at every frequency."""
    w = w - w.mean(axis=0)
    f, P = signal.csd(w[:, :, None], w[:, None, :], fs=fs, nperseg=nperseg, nfft=nfft, axis=0)
    return f, P


def svd_spectrum(P: np.ndarray):
    U, S, _ = np.linalg.svd(P)
    return S, U


def _sdof_log(f, logA, fn, zeta, logB):
    return np.log(np.exp(logA) / ((fn ** 2 - f ** 2) ** 2 + (2 * zeta * fn * f) ** 2) + np.exp(logB))


def fit_peak(f: np.ndarray, s: np.ndarray, band: tuple[float, float], half_width: float) -> dict:
    """Locate the dominant peak of spectrum ``s`` inside ``band`` and refine it with an SDOF fit."""
    lo, hi = band
    m = (f >= lo) & (f <= hi) & ~near_mains(f)
    if m.sum() < 5:
        return {'freq': np.nan, 'zeta': np.nan, 'peak_freq': np.nan, 'prominence': np.nan, 'ok': False}
    ff, logs = f[m], np.log(np.maximum(s[m], 1e-300))
    k = int(np.argmax(logs))
    f0 = float(ff[k])
    prominence = float(logs[k] - np.median(logs))
    w = (ff >= f0 * (1 - half_width)) & (ff <= f0 * (1 + half_width))
    p0 = [logs[k] + 2 * np.log(2 * 0.005 * f0 * f0), f0, 0.005, float(np.median(logs))]
    try:
        p, _ = optimize.curve_fit(_sdof_log, ff[w], logs[w], p0=p0,
                                  bounds=([-np.inf, lo, 1e-4, -np.inf], [np.inf, hi, 0.2, np.inf]),
                                  maxfev=5000)
        fn, zeta = float(p[1]), float(p[2])
        ok = abs(fn - f0) <= half_width * f0
    except (RuntimeError, ValueError):
        fn, zeta, ok = f0, np.nan, False
    return {'freq': fn if ok else f0, 'zeta': zeta if ok else np.nan, 'peak_freq': f0,
            'prominence': prominence, 'ok': bool(ok)}


def real_mode_shape(u: np.ndarray) -> np.ndarray:
    """Rotate a complex singular vector so its largest component is real and positive; unit norm."""
    j = int(np.argmax(np.abs(u)))
    v = np.real(u * np.exp(-1j * np.angle(u[j])))
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def modal_from_csd(f: np.ndarray, P: np.ndarray, channels, modes=WINDOW_MODES, prefix: str = 'fdd') -> dict:
    """Modal features from a (precomputed) CSD matrix restricted to a channel subset.

    channels: 0-based indices into Acc1..Acc4. With one channel the first singular value is the
    auto-spectrum, so only frequencies and damping are returned (no mode shapes).
    """
    channels = list(channels)
    Ps = P[:, channels][:, :, channels]
    S, U = svd_spectrum(Ps)
    s1 = S[:, 0]
    out = {}
    for k in modes:
        r = fit_peak(f, s1, MODE_BANDS[k], FIT_HALF_WIDTH[k])
        out[f'{prefix}_f{k}'] = r['freq']
        out[f'{prefix}_zeta{k}'] = r['zeta']
        out[f'qc_{prefix}_ok{k}'] = int(r['ok'])          # quality flag, never used as a feature
        out[f'qc_{prefix}_prom{k}'] = r['prominence']
        if len(channels) > 1 and np.isfinite(r['freq']):
            idx = int(np.argmin(np.abs(f - r['freq'])))
            phi = real_mode_shape(U[idx, :, 0])
            for c, val in zip(channels, phi):
                out[f'{prefix}_phi{k}_acc{c + 1}'] = float(val)
    return out


def window_csd(w: np.ndarray, fs: float, nperseg: int = 4096, nfft_factor: int = 4, fmax: float = 175.0):
    """CSD matrix of one analysis window, truncated at fmax to save memory."""
    f, P = csd_matrix(w, fs, nperseg, nfft=nfft_factor * nperseg)
    keep = f <= fmax
    return f[keep], P[keep]


def state_csd(x: np.ndarray, fs: float, starts, n: int, accepted, nperseg: int = 16384,
              nfft_factor: int = 4, fmax: float = 175.0):
    """CSD matrix averaged over all accepted windows of a recording (finer resolution, more averages).

    Used for state-level estimates, in particular mode 1 (~3.6 Hz), which is too weakly excited to be
    tracked reliably in single 30 s windows.
    """
    acc_sum, f_out, n_used = None, None, 0
    for s0, ok in zip(starts, accepted):
        if not ok:
            continue
        f, P = csd_matrix(x[s0:s0 + n], fs, min(nperseg, n), nfft=nfft_factor * min(nperseg, n))
        keep = f <= fmax
        acc_sum = P[keep] if acc_sum is None else acc_sum + P[keep]
        f_out, n_used = f[keep], n_used + 1
    if acc_sum is None:
        return None, None
    return f_out, acc_sum / n_used
