"""Validate the FDD frequency estimates against the authors' identified eigenfrequencies.

Outputs
  results/tables/fdd_validation_states.csv   per-state comparison (modes 2-4)
  results/tables/fdd_validation_summary.csv  bias / scatter per mode
  results/tables/window_rejections.csv       windows dropped because of transients
  results/figures/fdd_validation.png
"""
from pathlib import Path
import argparse, json, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy import signal
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_io import read_metadata, load_recording
from src.signal_quality import highpass, accepted_windows
from src.fdd import window_csd, modal_from_csd, state_csd, fit_peak, svd_spectrum, MODE_BANDS, FIT_HALF_WIDTH


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metadata', default='data/metadata.csv')
    ap.add_argument('--config', default='config.json')
    ap.add_argument('--modal', default='data/raw/CantileverBeam/Data/ModalProperties/LiveBeamModalData.mat')
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    meta = read_metadata(args.metadata)
    W, OV, K = cfg['window_seconds'], cfg['window_overlap'], cfg['transient_k_sigma']
    rows, rej, perwin = [], [], {}
    for _, r in meta.iterrows():
        x, fs = load_recording(r.file)
        x = highpass(x, fs, cfg['highpass_hz'])
        starts, n, ok = accepted_windows(x, fs, W, OV, K)
        rej.append({'state_id': r.state_id, 'n_windows': len(starts), 'n_rejected': int((~ok).sum()),
                    'rejected_start_s': ';'.join(f'{s / fs:.0f}' for s in starts[~ok])})
        wf = []
        for s0, good in zip(starts, ok):
            if good:
                f, P = window_csd(x[s0:s0 + n], fs, cfg['fdd_nperseg'])
                d = modal_from_csd(f, P, [0, 1, 2, 3]); d['t0'] = s0 / fs
                d['s2_over_s1_f3'] = np.nan
                # second singular value at the mode-3 peak: close modes / noise indicator
                S, _ = svd_spectrum(P); j = int(np.argmin(np.abs(f - d['fdd_f3'])))
                d['s2_over_s1_f3'] = S[j, 1] / S[j, 0]
                wf.append(d)
        wf = pd.DataFrame(wf); perwin[r.state_id] = wf
        fS, PS = state_csd(x, fs, starts, n, ok, nperseg=cfg['fdd_state_nperseg'])
        st = {}
        S, _ = svd_spectrum(PS)
        for k in range(1, 7):
            res = fit_peak(fS, S[:, 0], MODE_BANDS[k], FIT_HALF_WIDTH[k])
            st[f'state_f{k}'] = res['freq']; st[f'state_prom{k}'] = res['prominence']
        rows.append({'state_id': r.state_id, 'day': r.day, 'position_cm': r.position_cm, 'mass_g': r.mass_g,
                     'is_reference': r.is_reference, 'n_win': len(wf),
                     **{f'win_f{k}': wf[f'fdd_f{k}'].mean() for k in range(2, 7)},
                     **{f'win_sd_f{k}': wf[f'fdd_f{k}'].std(ddof=1) for k in range(2, 7)}, **st})
        print(f'{r.state_id:12s} windows={len(starts):2d} rejected={int((~ok).sum())}  f2-6=' +
              ' '.join(f"{wf[f'fdd_f{k}'].mean():8.3f}" for k in range(2, 7)) + f"  f1(state)={st['state_f1']:.3f} prom={st['state_prom1']:.2f}")
    est = pd.DataFrame(rows)
    Path('results/tables').mkdir(parents=True, exist_ok=True); Path('results/figures').mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rej).to_csv('results/tables/window_rejections.csv', index=False)

    # ---- authors' identified frequencies (modes 2-4), one value per state ----
    m = loadmat(args.modal)
    A, R, C = m['mfFreqAna'], m['mfFreqRef'], m['mfMassCase']
    auth = []
    for _, r in est[est.is_reference == 0].iterrows():
        idx = (C[:, 0] == r.position_cm) & (C[:, 1] == r.mass_g)
        auth.append({'state_id': r.state_id, **{f'auth_f{k}': A[idx, k - 2].mean() for k in (2, 3, 4)},
                     **{f'auth_ref_f{k}': R[idx, k - 2].mean() for k in (2, 3, 4)}})
    cmp_ = est.merge(pd.DataFrame(auth), on='state_id', how='left')
    refs = est[est.is_reference == 1].set_index('day')
    summ = []
    for k in (2, 3, 4):
        ch = cmp_[cmp_.is_reference == 0]
        d_abs = ch[f'win_f{k}'] - ch[f'auth_f{k}']
        mine_rel = 100 * (ch[f'win_f{k}'] / ch.day.map(refs[f'win_f{k}']) - 1)
        auth_rel = 100 * (ch[f'auth_f{k}'] / ch[f'auth_ref_f{k}'] - 1)
        cmp_.loc[ch.index, f'mine_rel{k}'] = mine_rel; cmp_.loc[ch.index, f'auth_rel{k}'] = auth_rel
        summ.append({'mode': k, 'bias_hz': d_abs.mean(), 'sd_diff_hz': d_abs.std(ddof=1),
                     'bias_pct': 100 * (d_abs / ch[f'auth_f{k}']).mean(),
                     'corr_rel_shift': np.corrcoef(mine_rel, auth_rel)[0, 1],
                     'rmse_rel_shift_pct': float(np.sqrt(np.mean((mine_rel - auth_rel) ** 2))),
                     'median_window_sd_hz': est[f'win_sd_f{k}'].median()})
    summ = pd.DataFrame(summ)
    cmp_.to_csv('results/tables/fdd_validation_states.csv', index=False)
    summ.to_csv('results/tables/fdd_validation_summary.csv', index=False)
    print('\nFDD (window mean) vs authors, changed states:'); print(summ.round(4).to_string(index=False))

    # ---- references: my same-day reference vs the reference vectors the authors paired per day ----
    print('\nReference recordings (window means, first half | second half):')
    for _, r in est[est.is_reference == 1].iterrows():
        wf = perwin[r.state_id]; h = len(wf) // 2
        a, b = wf.iloc[:h], wf.iloc[h:]
        print(f"  day {r.day}: all={[round(r[f'win_f{k}'], 3) for k in (2, 3, 4)]}  "
              f"1st={[round(a[f'fdd_f{k}'].mean(), 3) for k in (2, 3, 4)]}  2nd={[round(b[f'fdd_f{k}'].mean(), 3) for k in (2, 3, 4)]}")
    for d in (1, 2, 3):
        ch = cmp_[(cmp_.is_reference == 0) & (cmp_.day == d)]
        print(f"  authors' paired reference for day-{d} states (mean): {[round(ch[f'auth_ref_f{k}'].mean(), 3) for k in (2, 3, 4)]}")
    wf = perwin['ref_day2']
    print('\nDay-2 reference, mode 3 per window (t0 s: f3 Hz, s2/s1):')
    print('  ' + ', '.join(f'{t:.0f}:{f3:.3f}/{q:.2f}' for t, f3, q in zip(wf.t0, wf.fdd_f3, wf.s2_over_s1_f3)))

    # ---- mains harmonics inside the mode-5/6 bands ----
    x, fs = load_recording(meta[meta.state_id == 'ref_day1'].file.iloc[0]); x = highpass(x, fs, 1.0)
    f, p = signal.welch(x[:, 3], fs=fs, nperseg=32768)
    for h in (100.0, 150.0):
        near = (np.abs(f - h) < 0.15); ctx = (np.abs(f - h) < 3) & ~near
        print(f'mains check {h:.0f} Hz: peak/median-context = {p[near].max() / np.median(p[ctx]):.1f}')

    # ---- figure ----
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, k in zip(axes, (2, 3, 4)):
        ch = cmp_[cmp_.is_reference == 0]
        ax.scatter(ch[f'auth_rel{k}'], ch[f'mine_rel{k}'], c=ch.day, cmap='viridis', s=25)
        lim = [min(ch[f'auth_rel{k}'].min(), ch[f'mine_rel{k}'].min()) - 0.3, 0.8]
        ax.plot(lim, lim, 'k--', lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("authors' shift (%)"); ax.set_ylabel('FDD shift vs same-day reference (%)')
        ax.set_title(f'mode {k}')
    fig.suptitle('Relative frequency shift per state: FDD (this work) vs authors (colour = day)')
    fig.tight_layout(); fig.savefig('results/figures/fdd_validation.png', dpi=200); plt.close(fig)


if __name__ == '__main__':
    main()
