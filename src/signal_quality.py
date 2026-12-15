"""Signal conditioning and window bookkeeping shared by all feature families."""
from __future__ import annotations
import numpy as np
from scipy import signal


def highpass(x: np.ndarray, fs: float, cutoff_hz: float = 1.0, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth high-pass (removes sensor offset and sub-Hz drift)."""
    sos = signal.butter(order, cutoff_hz, btype='highpass', fs=fs, output='sos')
    return signal.sosfiltfilt(sos, x, axis=0)


def robust_sigma(x: np.ndarray) -> np.ndarray:
    """Per-channel noise scale from the median absolute deviation."""
    med = np.median(x, axis=0)
    return 1.4826 * np.median(np.abs(x - med), axis=0)


def window_starts(n_samples: int, fs: float, window_seconds: float, overlap: float):
    n = int(round(window_seconds * fs))
    hop = max(1, int(round(n * (1.0 - overlap))))
    return np.arange(0, max(0, n_samples - n + 1), hop), n


def transient_mask(x: np.ndarray, k: float = 15.0) -> np.ndarray:
    """True for samples where any channel deviates from its median by more than k robust sigmas.

    Several recordings contain short knocks (e.g. the first 5 s of 80 cm/10 g and the first 3 s of the
    day-3 reference) that are not part of the stationary white-noise response.
    """
    med = np.median(x, axis=0)
    return (np.abs(x - med) > k * robust_sigma(x)).any(axis=1)


def accepted_windows(x: np.ndarray, fs: float, window_seconds: float, overlap: float, k: float = 15.0):
    """Window start indices, window length and a boolean 'accepted' flag (no transient inside)."""
    starts, n = window_starts(len(x), fs, window_seconds, overlap)
    bad = transient_mask(x, k)
    csum = np.concatenate([[0], np.cumsum(bad)])
    n_bad = csum[starts + n] - csum[starts]
    return starts, n, n_bad == 0
