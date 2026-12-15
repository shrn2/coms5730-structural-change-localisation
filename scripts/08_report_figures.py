"""Descriptive figures for the report (data design, FDD spectra, mode shapes, shift fingerprints)."""
from pathlib import Path
import sys, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import linalg
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings('ignore')
from src.data_io import read_metadata, load_recording
from src.datasets import fe_table, load_features, task_b_frame
from src.fdd import MODE_BANDS, state_csd, svd_spectrum, real_mode_shape
from src.physics import FEBeam
from src.signal_quality import accepted_windows, highpass

F, T = Path('results/figures'), Path('results/tables')
BEAM = 'data/raw/CantileverBeam/Data/BeamData/LiveBeamData.mat'


def design_matrix(meta):
    ch = meta[meta.is_reference == 0].copy()
    ch['position_cm'] = ch['position_cm'].astype(int)
    masses = sorted(ch.mass_g.unique()); positions = [40, 60, 80, 100, 120]
    M = np.full((len(positions), len(masses)), np.nan)
    for r in ch.itertuples():
        M[positions.index(r.position_cm), masses.index(r.mass_g)] = r.day
    fig, ax = plt.subplots(figsize=(7, 3.2))
    cmap = plt.get_cmap('Set2', 3)
    im = ax.imshow(M, cmap=cmap, vmin=0.5, vmax=3.5, aspect='auto')
    for i in range(len(positions)):
        for j in range(len(masses)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f'D{int(M[i, j])}', ha='center', va='center', fontsize=9)
    ax.set_xticks(range(len(masses))); ax.set_xticklabels([f'{m:g}' for m in masses])
    ax.set_yticks(range(len(positions))); ax.set_yticklabels(positions)
    ax.set_xlabel('Added mass (g)'); ax.set_ylabel('Mass position (cm)')
    ax.set_title('Measurement day of each of the 34 mass states (one reference per day in addition)', fontsize=9)
    fig.tight_layout(); fig.savefig(F / 'data_design_matrix.png', dpi=200); plt.close(fig)


def spectra(meta):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for sid, lab in [('ref_day1', 'reference (day 1)'), ('p80_m50', '80 cm, 50 g'), ('p120_m50', '120 cm, 50 g')]:
        r = meta[meta.state_id == sid].iloc[0]
        x, fs = load_recording(r.file); x = highpass(x, fs, 1.0)
        st, n, ok = accepted_windows(x, fs, 30.0, 0.5, 15.0)
        f, P = state_csd(x, fs, st, n, ok, nperseg=16384)
        S, _ = svd_spectrum(P)
        ax.semilogy(f, S[:, 0], lw=0.7, label=lab)
    ax.set_ylim(1e-8, 5e-3)
    for k, (lo, hi) in MODE_BANDS.items():
        ax.axvspan(lo, hi, color='grey', alpha=0.12)
        ax.text((lo + hi) / 2, 2.5e-3, f'mode {k}', ha='center', va='bottom', fontsize=7)
    ax.set_xlim(0, 175); ax.set_xlabel('Frequency (Hz)'); ax.set_ylabel('First singular value of CSD matrix')
    ax.set_title('FDD spectra (grey bands = search bands of modes 1-6)', fontsize=10); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(F / 'fdd_spectra.png', dpi=200); plt.close(fig)


def mode_shapes(meta):
    fe = FEBeam(BEAM)
    w, V = linalg.eigh(fe.K, fe.M, subset_by_index=[0, 5])
    dofs = [(node - 6 - 1) * 2 for node in (51, 73, 95, 117)]
    fe_shapes = {k + 1: real_mode_shape(V[dofs, k].astype(complex)) for k in range(6)}
    df = load_features(30)
    ref = df[df.is_reference == 1]
    rows = []
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.8), sharey=True)
    for ax, k in zip(axes, range(2, 7)):
        cols = [f'fdd_phi{k}_acc{c}' for c in range(1, 5)]
        Vm = ref[cols].to_numpy(); Vm = Vm * np.sign(Vm @ fe_shapes[k])[:, None]
        mean = Vm.mean(0); mean /= np.linalg.norm(mean)
        mac = float((mean @ fe_shapes[k]) ** 2)
        rows.append({'mode': k, 'MAC_FDD_vs_FE': mac})
        ax.plot([50, 72, 94, 116], fe_shapes[k], 'k--o', ms=3, label='FE model')
        ax.plot([50, 72, 94, 116], mean, 'C1-o', ms=3, label='FDD (references)')
        ax.axhline(0, color='grey', lw=0.5); ax.set_title(f'mode {k}  MAC={mac:.3f}', fontsize=9); ax.set_xlabel('Sensor (cm)')
    axes[0].set_ylabel('Unit mode shape'); axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(F / 'mode_shapes_fdd_vs_fe.png', dpi=200); plt.close(fig)
    pd.DataFrame(rows).to_csv(T / 'mode_shape_mac_fdd_vs_fe.csv', index=False)


def fingerprints():
    B = task_b_frame(load_features(30))
    shift = [f'fdd_rel_df{k}' for k in range(1, 7)]
    sm = B.groupby('state_id').agg({**{c: 'mean' for c in shift}, 'position_cm': 'first', 'mass_g': 'first'})
    table, pos, mass = fe_table()
    fig, axes = plt.subplots(1, 5, figsize=(14, 3), sharey=True)
    for ax, p in zip(axes, [40, 60, 80, 100, 120]):
        meas = sm[(sm.position_cm == p) & (sm.mass_g == 25)][shift].to_numpy().ravel()
        sim = table[list(pos).index(p), list(mass).index(25.0)]
        x = np.arange(1, 7)
        ax.bar(x - 0.18, meas, 0.36, label='measured (FDD)'); ax.bar(x + 0.18, sim, 0.36, label='FE model')
        ax.set_title(f'{p} cm, 25 g', fontsize=9); ax.set_xticks(x); ax.set_xlabel('mode'); ax.axhline(0, color='k', lw=0.5)
    axes[0].set_ylabel('Frequency shift (%)'); axes[0].legend(fontsize=7)
    fig.suptitle('Shift fingerprints: which modes move depends on where the mass is', fontsize=10)
    fig.tight_layout(); fig.savefig(F / 'shift_fingerprints_25g.png', dpi=200); plt.close(fig)


def main():
    F.mkdir(parents=True, exist_ok=True); T.mkdir(parents=True, exist_ok=True)
    meta = read_metadata('data/metadata.csv')
    design_matrix(meta); spectra(meta); mode_shapes(meta); fingerprints()
    print('figures written')


if __name__ == '__main__':
    main()
