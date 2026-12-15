"""Build window-level feature tables for every window length.

For each recording: high-pass copy (FDD, transient detection) and raw copy (proposal features).
Windows containing transients are dropped (logged in results/tables/window_rejections_w<L>.csv).
Reference recordings are split in time: windows that end before the midpoint form the 'first' part
(used only to define the same-day baseline), windows that start after it form the 'second' part
(held-out reference windows). Windows straddling the midpoint are discarded.

Outputs (no reference-relative or drift-corrected columns are stored; those are computed in-fold):
  data/processed/features_w<L>.csv          proposal features + FDD (4 sensors) + state-level modes
  data/processed/features_sensors_w30.csv   FDD modes 2-6 for every sensor subset (sensor ablation)
"""
from pathlib import Path
import argparse, itertools, json, sys, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_io import read_metadata, load_recording
from src.signal_quality import highpass, accepted_windows
from src.feature_engineering import extract_window_features
from src.fdd import window_csd, modal_from_csd, state_csd, svd_spectrum, fit_peak, MODE_BANDS, FIT_HALF_WIDTH

SUBSETS = [c for r in range(1, 5) for c in itertools.combinations(range(4), r)]


def subset_prefix(c):
    return 'fddS' + ''.join(str(i + 1) for i in c)


def nperseg_for(L, fs):
    return int(2 ** round(np.log2(L * fs / 4.4)))


def state_modes(x, fs, starts, n, ok, nperseg):
    f, P = state_csd(x, fs, starts, n, ok, nperseg=nperseg)
    out = {}
    if f is None:
        return out
    S, _ = svd_spectrum(P)
    for k in range(1, 7):
        r = fit_peak(f, S[:, 0], MODE_BANDS[k], FIT_HALF_WIDTH[k])
        out[f'state_f{k}'] = r['freq']
        out[f'qc_state_prom{k}'] = r['prominence']
    return out


def process(row, cfg, L, with_subsets):
    x_raw, fs = load_recording(row['file'])
    x = highpass(x_raw, fs, cfg['highpass_hz'])
    starts, n, ok = accepted_windows(x, fs, L, cfg['window_overlap'], cfg['transient_k_sigma'])
    nps = nperseg_for(L, fs)
    mid = len(x) / 2
    if row['is_reference']:
        part = np.where(starts + n <= mid, 'first', np.where(starts >= mid, 'second', ''))
    else:
        part = np.full(len(starts), 'all')
    state = {p: state_modes(x, fs, starts[part == p], n, ok[part == p], min(16384, n))
             for p in sorted(set(part) - {''})}
    rows, sens = [], []
    for i, (s0, good, p) in enumerate(zip(starts, ok, part)):
        if not good or p == '':
            continue
        meta = {'state_id': row['state_id'], 'day': row['day'], 'position_cm': row['position_cm'],
                'mass_g': row['mass_g'], 'is_reference': row['is_reference'], 'window_idx': i,
                't_start_s': s0 / fs, 'part': p}
        feat = extract_window_features(x_raw[s0:s0 + n], fs, cfg['spectral_fmin_hz'], cfg['spectral_fmax_hz'])
        f, P = window_csd(x[s0:s0 + n], fs, nps)
        feat.update(modal_from_csd(f, P, [0, 1, 2, 3], prefix='fdd'))
        rows.append({**meta, **state[p], **feat})
        if with_subsets:
            d = {'state_id': row['state_id'], 'window_idx': i}
            for c in SUBSETS:
                if len(c) < 4:
                    d.update({k: v for k, v in modal_from_csd(f, P, c, prefix=subset_prefix(c)).items()
                              if not k.startswith('qc_')})
            sens.append(d)
    log = {'state_id': row['state_id'], 'window_s': L, 'n_windows': len(starts),
           'n_rejected_transient': int((~ok).sum()),
           'rejected_start_s': ';'.join(f'{s / fs:.0f}' for s in starts[~ok]),
           'n_dropped_midpoint': int(((part == '') & ok).sum())}
    return rows, sens, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metadata', default='data/metadata.csv')
    ap.add_argument('--config', default='config.json')
    ap.add_argument('--windows', type=float, nargs='*', default=None)
    ap.add_argument('--n-jobs', type=int, default=8)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    meta = read_metadata(args.metadata)
    meta['position_cm'] = pd.to_numeric(meta['position_cm'], errors='coerce')
    lengths = args.windows or cfg['window_lengths_ablation_s']
    Path('data/processed').mkdir(parents=True, exist_ok=True)
    Path('results/tables').mkdir(parents=True, exist_ok=True)
    for L in lengths:
        t0 = time.time()
        with_subsets = abs(L - cfg['window_seconds']) < 1e-9
        out = Parallel(n_jobs=args.n_jobs)(delayed(process)(r, cfg, L, with_subsets)
                                            for r in meta.to_dict('records'))
        df = pd.DataFrame([r for o in out for r in o[0]])
        df.to_csv(f'data/processed/features_w{int(L)}.csv', index=False)
        pd.DataFrame([o[2] for o in out]).to_csv(f'results/tables/window_rejections_w{int(L)}.csv', index=False)
        if with_subsets:
            pd.DataFrame([r for o in out for r in o[1]]).to_csv('data/processed/features_sensors_w30.csv', index=False)
        per_state = df.groupby('state_id').size()
        print(f'window {L:>4.0f} s: {len(df)} windows, {df.state_id.nunique()} states, '
              f'windows/state min={per_state.min()} median={per_state.median():.0f}, '
              f'{df.shape[1]} columns, {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
