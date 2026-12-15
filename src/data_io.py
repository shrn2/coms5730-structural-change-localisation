from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat

# Accelerometer order used everywhere in this project (distance from clamp).
CHANNEL_ORDER = ('Acc1', 'Acc2', 'Acc3', 'Acc4')
SENSOR_POSITIONS_CM = {'Acc1': 50, 'Acc2': 72, 'Acc3': 94, 'Acc4': 116}


def _numeric_arrays_from_mat(obj):
    arrays = []
    for key, value in obj.items():
        if key.startswith('__'):
            continue
        if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number):
            arrays.append((key, value))
    return arrays


def load_recording(path: str | Path) -> tuple[np.ndarray, float | None]:
    """Return (acc, fs): acc has shape (n_samples, 4) ordered Acc1..Acc4 (50, 72, 94, 116 cm).

    The Hannover raw files store a MATLAB struct ``Dat`` with fields ``Fs``, ``Data`` and
    ``ChannelNames``. The channels are stored in the order Acc4, Acc3, Acc2, Acc1, so they
    are reordered here by name. Other formats fall back to :func:`load_acceleration_file`
    and return ``fs=None``.
    """
    path = Path(path)
    if path.suffix.lower() == '.mat':
        mat = loadmat(path, squeeze_me=True, struct_as_record=False)
        if 'Dat' in mat:
            dat = mat['Dat']
            names = [str(n) for n in np.atleast_1d(dat.ChannelNames)]
            data = np.asarray(dat.Data, dtype=float)
            missing = [c for c in CHANNEL_ORDER if c not in names]
            if missing:
                raise ValueError(f'{path.name}: channels {missing} not found in {names}')
            order = [names.index(c) for c in CHANNEL_ORDER]
            return data[:, order], float(dat.Fs)
    return load_acceleration_file(path), None


def load_acceleration_file(path: str | Path, expected_channels: int = 4) -> np.ndarray:
    """Return acceleration data with shape (n_samples, n_channels)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == '.npy':
        arr = np.load(path)
    elif suffix in {'.csv', '.txt'}:
        try:
            arr = pd.read_csv(path).select_dtypes(include=[np.number]).to_numpy()
        except Exception:
            arr = np.loadtxt(path)
    elif suffix == '.mat':
        mat = loadmat(path, squeeze_me=True, struct_as_record=False)
        if 'Dat' in mat:  # Hannover format: delegate so that channels are reordered by name
            return load_recording(path)[0]
        candidates = _numeric_arrays_from_mat(mat)
        if not candidates:
            raise ValueError(f'No numeric arrays found in {path}')
        ranked = []
        for key, a in candidates:
            a = np.asarray(a)
            score = 0
            if a.ndim == 2:
                score += 100
            if expected_channels in a.shape:
                score += 1000
            score += a.size / 1e6
            ranked.append((score, key, a))
        _, key, arr = max(ranked, key=lambda x: x[0])
        print(f'Using MAT variable {key!r} from {path.name}, shape={np.shape(arr)}')
    else:
        raise ValueError(f'Unsupported file type: {suffix}')

    arr = np.asarray(arr, dtype=float)
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f'Expected a 2-D array in {path}; got shape {arr.shape}')
    if arr.shape[0] == expected_channels and arr.shape[1] != expected_channels:
        arr = arr.T
    return arr


def read_metadata(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, comment='#')
    required = {'file', 'state_id', 'day', 'position_cm', 'mass_g', 'is_reference'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Missing metadata columns: {sorted(missing)}')
    if df.empty:
        raise ValueError('metadata.csv is empty. Run scripts/00b_make_metadata.py or fill it by hand.')
    df['is_reference'] = df['is_reference'].astype(int)
    if df['state_id'].duplicated().any():
        raise ValueError('state_id must be unique (one row per recording).')
    return df
