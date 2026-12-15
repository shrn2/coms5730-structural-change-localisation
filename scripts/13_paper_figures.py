"""Figures for the final paper (report/paper/figures/*.pdf).

Every figure is drawn at its printed size (text width 6.5 in), with all text at 10 pt, and saved without
bounding-box cropping, so that LaTeX includes it 1:1 (no scaling). Numbers come from results/tables/*.csv;
no experiment is re-run. The spectra, mode shapes and beam schematic read the raw data / FE model.

Colours: categorical slots of a validated colour-blind-safe palette in fixed order
(blue = FDD features, orange = proposal features, aqua = curve classifier, yellow = FE model);
positions use a validated one-hue ordinal ramp plus distinct markers. Line style / marker carry the
model (solid circle = logistic regression, dashed square = random forest) for grey-scale printing.
"""
from pathlib import Path
import sys, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings('ignore')

OUT, T = Path('report/paper/figures'), Path('results/tables')
W = 6.5
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 10, 'axes.titlesize': 10, 'axes.labelsize': 10, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
    'legend.fontsize': 10, 'legend.title_fontsize': 10, 'figure.titlesize': 10,
    'pdf.fonttype': 42, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 3, 'ytick.major.size': 3, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': '#e8e8e8', 'grid.linewidth': 0.5, 'axes.axisbelow': True,
    'lines.linewidth': 1.6, 'lines.markersize': 5.5, 'legend.frameon': False, 'legend.handlelength': 2.2,
    'axes.titlelocation': 'left', 'axes.titlepad': 4,
})
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'
INK, GREY = '#191919', '#666666'
POS = [40, 60, 80, 100, 120]
POS_COL = dict(zip(POS, ['#84b9f3', '#519ced', '#2370cd', '#1757ac', '#0e3d7e']))
POS_MK = dict(zip(POS, ['o', 's', '^', 'D', 'v']))
MASSES = [1.0, 2.5, 5.0, 10.0, 15.0, 20.0, 25.0, 50.0]
MLAB = ['1', '2.5', '5', '10', '15', '20', '25', '50']
SEQ = LinearSegmentedColormap.from_list('seq', ['#ffffff', '#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
SHIFT = [f'fdd_rel_df{k}' for k in range(1, 7)]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.pdf')          # no bbox_inches: the page is exactly the printed size
    plt.close(fig)


def series_style(model):
    return {'logistic': dict(marker='o', ls='-'), 'random_forest': dict(marker='s', ls='--', mfc='white'),
            'gradient_boosting': dict(marker='D', ls='-.')}.get(model, dict(marker='^', ls='-'))


# ------------------------------------------------------------------------------------------ Figure 1
def fig_setup_design():
    """Top: the beam drawn horizontally, outline to scale (equal aspect, both axes in cm).
    Bottom: design matrix of measurement days. Axes are placed in inches so the aspect stays exact."""
    from scipy.io import loadmat
    rhoL = loadmat('data/raw/CantileverBeam/Data/BeamData/LiveBeamData.mat')['rhoLs'].ravel().astype(float)
    width = rhoL / (7850 * 0.003) * 100.0                       # cm, one value per 1 cm element
    z = np.arange(len(width) + 1)                               # element edges, cm from the clamp end
    wz = np.r_[width, width[-1]]
    H = 3.3
    fig = plt.figure(figsize=(W, H))
    x0, x1, y0, y1 = -7.0, 124.0, -5.4, 17.0                    # beam panel limits, cm
    s = (W - 0.1) / (x1 - x0)                                   # inches per cm
    bh = (y1 - y0) * s
    ax = fig.add_axes([0.05 / W, 1 - (0.03 + bh) / H, (x1 - x0) * s / W, bh / H])
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect('equal')
    ax.axis('off')
    outline = np.c_[np.r_[z, z[::-1]], np.r_[np.zeros(len(z)), wz[::-1]]]   # straight edge + tapered edge
    ax.add_patch(Polygon(outline, closed=True, fc='#e9eef5', ec=INK, lw=0.8))
    ax.add_patch(Rectangle((-6, -1.5), 11, 18, fc='#bdbdbd', ec=INK, lw=0.6, hatch='////'))
    ax.text(-0.5, -2.0, 'clamp', ha='center', va='top')
    for k, zz in enumerate([50, 72, 94, 116], 1):
        ax.plot(zz, 0, marker='s', ms=6, color=BLUE, mec='white', mew=0.6, zorder=4, clip_on=False)
        ax.text(zz, -2.0, f'A{k} ({zz})', ha='center', va='top')
    for zz in POS:
        y = np.interp(zz, z, wz)
        ax.plot(zz, y, marker='o', ms=6.5, color=ORANGE, mec='white', mew=0.6, zorder=4, clip_on=False)
        ax.text(zz, y + 1.6, f'{zz}', ha='center', va='bottom')
    ax.plot(21, 7.5, marker='x', ms=7, mew=1.6, color=INK, zorder=4)
    ax.text(24, 7.5, 'shaker', ha='left', va='center')
    # design matrix
    meta = pd.read_csv('data/metadata.csv')
    ch = meta[meta['is_reference'] == 0].copy()
    ch['position_cm'] = ch['position_cm'].astype(float).astype(int)
    left, bottom = 0.62, 0.47
    bx = fig.add_axes([left / W, bottom / H, (W - left - 0.08) / W, (H - 0.03 - bh - 0.14 - bottom) / H])
    tints = {1: '#c5ddf7', 2: '#fcd0ba', 3: '#b3eadf'}
    for r in ch.itertuples():
        i, j = POS.index(r.position_cm), MASSES.index(float(r.mass_g))
        bx.add_patch(Rectangle((j - 0.46, i - 0.44), 0.92, 0.88, fc=tints[int(r.day)], ec='none'))
        bx.text(j, i, f'D{int(r.day)}', ha='center', va='center')
    bx.set_xlim(-0.6, 7.6); bx.set_ylim(4.6, -0.6)
    bx.set_xticks(range(8)); bx.set_xticklabels(MLAB)
    bx.set_yticks(range(5)); bx.set_yticklabels(POS)
    bx.set_xlabel('Added mass (g)'); bx.set_ylabel('Mass position (cm)')
    bx.grid(False)
    for sp in ('left', 'bottom'):
        bx.spines[sp].set_visible(False)
    bx.tick_params(length=0)
    save(fig, 'fig_setup_design')


# ------------------------------------------------------------------------------------------ Figure 2
def fig_spectra():
    from src.data_io import read_metadata, load_recording
    from src.fdd import MODE_BANDS, state_csd, svd_spectrum
    from src.signal_quality import accepted_windows, highpass
    meta = read_metadata('data/metadata.csv')
    fig, ax = plt.subplots(figsize=(W, 2.55), layout='constrained')
    for sid, lab, col, lw in [('ref_day1', 'reference (day 1)', INK, 0.9), ('p80_m50', '80 cm, 50 g', BLUE, 0.9),
                              ('p120_m50', '120 cm, 50 g', ORANGE, 0.9)]:
        r = meta[meta.state_id == sid].iloc[0]
        x, fs = load_recording(r.file)
        x = highpass(x, fs, 1.0)
        st, n, ok = accepted_windows(x, fs, 30.0, 0.5, 15.0)
        f, P = state_csd(x, fs, st, n, ok, nperseg=16384)
        S, _ = svd_spectrum(P)
        ax.plot(f, 10 * np.log10(S[:, 0]), lw=lw, color=col, label=lab)   # dB: no superscript tick labels
    ax.set_ylim(-80, -17)
    for k, (lo, hi) in MODE_BANDS.items():
        ax.axvspan(lo, hi, color='#bdbdbd', alpha=0.35, lw=0)
        ax.text((lo + hi) / 2, -22.5, str(k), ha='center', va='bottom')
    ax.set_xlim(0, 175)
    ax.set_xlabel('Frequency (Hz)'); ax.set_ylabel('First singular value (dB)')
    fig.legend(handles=[Line2D([], [], color=c, lw=2.0, label=l) for c, l in
                        [(INK, 'reference (day 1)'), (BLUE, '80 cm, 50 g'), (ORANGE, '120 cm, 50 g')]],
               loc='outside upper center', ncol=3, columnspacing=1.5)
    save(fig, 'fig_fdd_spectra')


# ------------------------------------------------------------------------------------------ Figure 3
def fig_fingerprints():
    from src.datasets import fe_table
    S = pd.read_csv(T / 'state_mean_shifts.csv')
    table, pos, mass = fe_table()
    fig, axes = plt.subplots(1, 5, figsize=(W, 2.35), sharey=True, layout='constrained')
    x = np.arange(1, 7)
    for ax, p in zip(axes, POS):
        meas = S[(S.position_cm == p) & (S.mass_g == 25)][SHIFT].to_numpy().ravel()
        sim = table[list(pos).index(p), list(mass).index(25.0)]
        ax.bar(x - 0.2, meas, 0.4, color=BLUE)
        ax.bar(x + 0.2, sim, 0.4, color=YELLOW)
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_title(f'{p} cm', loc='center'); ax.set_xticks(x); ax.set_xlabel('Mode')
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('Frequency shift (%)')
    fig.legend(handles=[Patch(color=BLUE, label='measured (FDD, same-day reference)'),
                        Patch(color=YELLOW, label='FE model')], loc='outside upper center', ncol=2)
    save(fig, 'fig_fingerprints')


# ------------------------------------------------------------------------------------------ Figure 4
def fig_geometry():
    S = pd.read_csv(T / 'state_mean_shifts.csv')
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.05), layout='constrained')
    for ax, (kx, ky), title in zip(axes, [(3, 4), (1, 3)], ['(a) modes 3 and 4', '(b) modes 1 and 3']):
        for p in POS:
            g = S[S.position_cm == p]
            X = g[SHIFT].to_numpy(float)
            v = np.linalg.svd(X, full_matrices=False)[2][0]
            v = v * np.sign((X @ v).mean())
            t = (X @ v).max() * 1.1
            ax.plot([0, v[kx - 1] * t], [0, v[ky - 1] * t], color=POS_COL[p], lw=1.0, zorder=2)
            ax.scatter(g[f'fdd_rel_df{kx}'], g[f'fdd_rel_df{ky}'], s=34, marker=POS_MK[p], color=POS_COL[p],
                       edgecolor=INK, linewidth=0.35, zorder=3, label=f'{p} cm')
        ax.axhline(0, color='#9c9c9c', lw=0.6, zorder=1); ax.axvline(0, color='#9c9c9c', lw=0.6, zorder=1)
        ax.set_xlabel(f'Δf{kx} (%)'); ax.set_ylabel(f'Δf{ky} (%)'); ax.set_title(title)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside upper center', ncol=5, columnspacing=1.0, handletextpad=0.2)
    save(fig, 'fig_class_geometry')


# ------------------------------------------------------------------------------------------ Figure 5
def _per_mass_panel(ax, table, series, title):
    x = np.arange(len(MASSES))
    for key, lab, col, mk, ls in series:
        row = table.loc[key]
        y = [row.get(c, np.nan) for c in table.columns]
        ax.plot(x, y, color=col, marker=mk, ls=ls, label=lab, mfc=col if ls == '-' else 'white', mec=col)
    ax.set_xticks(x); ax.set_xticklabels(MLAB); ax.set_ylim(-0.05, 1.05)
    ax.axhline(0.2, color='#9c9c9c', lw=0.8, ls=':')
    ax.set_title(title)


def fig_accuracy_by_mass():
    pm = pd.read_csv(T / 'taskB_per_mass_accuracy.csv').set_index(['features', 'model'])
    pm.columns = [float(c) for c in pm.columns]
    lomo = pd.read_csv(T / 'lomo_metrics.csv').set_index(['features', 'model'])
    lomo = lomo[[f'acc_{m:g}g' for m in MASSES]]
    lomo.columns = MASSES
    series = [(('FDD relative', 'logistic'), 'FDD relative, logistic regression', BLUE, 'o', '-'),
              (('generic (proposal)', 'gradient_boosting'), 'proposal (generic), gradient boosting', ORANGE, 's', '--'),
              (('shifts', 'physics curve'), 'curve classifier', AQUA, '^', '-'),
              (('shifts', 'FE model (modes 234)'), 'FE model, modes 2–4 (no training)', YELLOW, 'D', '-')]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.95), sharey=True, layout='constrained')
    _per_mass_panel(axes[0], pm[MASSES], series, '(a) Leave one state out')
    _per_mass_panel(axes[1], lomo, series, '(b) Leave one mass out')
    axes[0].set_ylabel('Share of states localised')
    for ax in axes:
        ax.set_xlabel('Added mass (g)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside upper center', ncol=2, columnspacing=1.2)
    save(fig, 'fig_accuracy_by_mass')


# ------------------------------------------------------------------------------------------ Figure 6
def fig_confusions():
    from sklearn.metrics import confusion_matrix
    P = pd.read_csv(T / 'taskB_loso_predictions.csv')
    P = P[P['protocol'] == 'loso']
    sel = [(('spectral (proposal)', 'gradient_boosting'), '(a) Proposal spectral, GB'),
           (('FDD shift direction + drift', 'logistic'), '(b) FDD direction, LR'),
           (('shifts', 'physics curve'), '(c) Curve classifier')]
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.55), layout='constrained')
    for ax, ((f, m), title) in zip(axes, sel):
        g = P[(P.features == f) & (P.model == m)]
        cm = confusion_matrix(g.true.astype(int), g.pred.astype(int), labels=POS)
        ax.imshow(cm, cmap=SEQ, vmin=0, vmax=8)
        for i in range(5):
            for j in range(5):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha='center', va='center', color='white' if cm[i, j] >= 5 else INK)
        acc = np.trace(cm) / cm.sum()
        ax.set_title(f'{title} ({acc:.2f})', loc='left')
        ax.set_xticks(range(5)); ax.set_xticklabels(POS); ax.set_yticks(range(5)); ax.set_yticklabels(POS)
        ax.set_xlabel('Predicted (cm)'); ax.grid(False)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel('True position (cm)')
    save(fig, 'fig_confusions')


# ------------------------------------------------------------------------------------------ Figure 7
def fig_detection():
    d = pd.read_csv(T / 'taskA_detection_by_mass.csv').set_index(['features', 'model'])
    d.columns = [float(c) for c in d.columns]
    o = pd.read_csv(T / 'taskA_offset_removed_by_mass.csv')
    o = o[o['offset_removed'].astype(str) == 'True'].set_index('model').drop(columns='offset_removed')
    o.columns = [float(c) for c in o.columns]
    fig, ax = plt.subplots(figsize=(W, 2.95), layout='constrained')
    x = np.arange(len(MASSES))
    rows = [(d.loc[('FDD relative', 'one_class_svm')], 'FDD relative, one-class SVM', BLUE, 'o', '-'),
            (d.loc[('FDD relative', 'mahalanobis')], 'FDD relative, Mahalanobis', AQUA, '^', '-'),
            (o.loc['one_class_svm'], 'Δf only, session offset removed, one-class SVM', YELLOW, 'D', '-'),
            (d.loc[('generic (proposal)', 'isolation_forest')], 'proposal (generic), isolation forest', ORANGE, 's', '--')]
    for row, lab, col, mk, ls in rows:
        ax.plot(x, [row.get(m, np.nan) for m in MASSES], color=col, marker=mk, ls=ls, label=lab,
                mfc=col if ls == '-' else 'white', mec=col)
    ax.set_xticks(x); ax.set_xticklabels(MLAB); ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel('Added mass (g)'); ax.set_ylabel('Share of states detected')
    fig.legend(*ax.get_legend_handles_labels(), loc='outside upper center', ncol=2, columnspacing=1.2)
    save(fig, 'fig_detection_by_mass')


# ------------------------------------------------------------------------------------------ Figure 8
def fig_validation_curves():
    c = pd.read_csv(T / 'ablation_model_complexity.csv')
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.85), sharey=True, layout='constrained')
    spec = {'logistic': ('(a) LR: C', 'C (log scale)'), 'random_forest': ('(b) RF: max. depth', 'Maximum depth'),
            'gradient_boosting': ('(c) GB: iterations', 'Boosting iterations')}
    for ax, model in zip(axes, spec):
        for feat, col, mk in [('FDD relative + drift', BLUE, 'o'), ('generic (proposal)', ORANGE, 's')]:
            g = c[(c.model == model) & (c.features == feat)]
            if model == 'logistic':
                x = np.log10(g['value'].astype(float)).to_numpy()
            else:
                x = np.arange(len(g))
            ax.plot(x, g['loso_accuracy'], color=col, marker=mk, ls='-')
            ax.plot(x, g['train_accuracy'], color=col, marker=mk, ls=':', mfc='white', mec=col)
        if model == 'logistic':
            ax.set_xticks([-3, -1, 1, 3]); ax.set_xticklabels(['0.001', '0.1', '10', '1000'])
        else:
            vals = c[(c.model == model) & (c.features == 'generic (proposal)')]['value'].tolist()
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels(['∞' if str(v) in ('None', 'nan') else str(int(float(v))) for v in vals])
        ax.set_title(spec[model][0]); ax.set_xlabel(spec[model][1]); ax.set_ylim(0.3, 1.03)
    axes[0].set_ylabel('Accuracy (states)')
    hs = [Line2D([], [], color=BLUE, marker='o', ls='-', label='FDD relative + drift: test (LOSO)'),
          Line2D([], [], color=BLUE, marker='o', ls=':', mfc='white', label='FDD relative + drift: training'),
          Line2D([], [], color=ORANGE, marker='s', ls='-', label='proposal (generic): test (LOSO)'),
          Line2D([], [], color=ORANGE, marker='s', ls=':', mfc='white', label='proposal (generic): training')]
    fig.legend(handles=hs, loc='outside upper center', ncol=2, columnspacing=1.2)
    save(fig, 'fig_validation_curves')


# ------------------------------------------------------------------------------------------ Figure 9
LC = {('FDD relative + drift', 'logistic'): (BLUE, 'FDD rel. + drift, LR'),
      ('FDD relative + drift', 'random_forest'): (BLUE, 'FDD rel. + drift, RF'),
      ('generic (proposal)', 'logistic'): (ORANGE, 'proposal, LR'),
      ('generic (proposal)', 'random_forest'): (ORANGE, 'proposal, RF'),
      ('shifts', 'physics curve'): (AQUA, 'curve classifier')}


def fig_learning_curves():
    a = pd.read_csv(T / 'sample_size_states.csv')
    b = pd.read_csv(T / 'sample_size_windows.csv')
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.95), sharey=True, layout='constrained')
    for (f, m), (col, lab) in LC.items():
        st = series_style(m)
        g = a[(a.features == f) & (a.model == m)]
        axes[0].errorbar(g['k_states'], g['mean'], yerr=g['std'].fillna(0), color=col, capsize=2, lw=1.4,
                         label=lab, mec=col, **st)
        g = b[(b.features == f) & (b.model == m)]
        if len(g):
            axes[1].errorbar(np.arange(len(g)), g['mean'], yerr=g['std'].fillna(0), color=col, capsize=2, lw=1.4,
                             mec=col, **st)
            axes[1].set_xticks(np.arange(len(g))); axes[1].set_xticklabels(g['windows_per_state'].astype(str))
    axes[0].set_xlabel('Training structural states'); axes[0].set_ylabel('Accuracy (states)')
    axes[1].set_xlabel('Windows per training state')
    axes[0].set_title('(a) More states'); axes[1].set_title('(b) More windows (33 states)')
    for ax in axes:
        ax.set_ylim(0.3, 1.02)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside upper center', ncol=3, columnspacing=1.0)
    save(fig, 'fig_learning_curves')


# ------------------------------------------------------------------------------------------ Figure 10
def fig_sensors():
    s = pd.read_csv(T / 'ablation_sensors.csv')
    fams = [('frequency shifts only (modes 2-6)', '(a) Frequency shifts', AQUA),
            ('FDD relative + drift (modes 2-6)', '(b) FDD relative + drift', BLUE),
            ('generic (proposal)', '(c) Proposal (generic)', ORANGE)]
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.85), sharey=True, layout='constrained')
    for ax, (fam, title, col) in zip(axes, fams):
        g = s[s.family == fam]
        for m, gm in g.groupby('model'):
            st = series_style(m)
            dx = {'logistic': -0.1, 'random_forest': 0.1}.get(m, 0.0)
            ax.scatter(gm['n_sensors'] + dx, gm['accuracy'], marker=st['marker'], s=22, color=col,
                       facecolor=col if m != 'random_forest' else 'white', linewidth=1.0, zorder=3)
            best = gm.groupby('n_sensors')['accuracy'].max()
            ax.plot(best.index + dx, best.values, color=col, ls=st['ls'], lw=1.2, zorder=2)
        ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel('Accelerometers'); ax.set_title(title)
        ax.set_ylim(0.2, 1.0)
    axes[0].set_ylabel('Accuracy (states)')
    hs = [Line2D([], [], color=GREY, marker='^', ls='-', label='curve classifier'),
          Line2D([], [], color=GREY, marker='o', ls='-', label='logistic regression'),
          Line2D([], [], color=GREY, marker='s', ls='--', mfc='white', label='random forest')]
    fig.legend(handles=hs, loc='outside upper center', ncol=3, columnspacing=1.2)
    save(fig, 'fig_sensor_ablation')


# ------------------------------------------------------------------------------------------ appendix
def fig_window_length():
    w = pd.read_csv(T / 'ablation_window_length.csv')
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.0), layout='constrained')
    for (f, m), (col, lab) in LC.items():
        g = w[(w.features == f) & (w.model == m)]
        if len(g):
            axes[0].plot(g['window_s'], g['accuracy'], color=col, label=lab, mec=col, **series_style(m))
    g = w.drop_duplicates('window_s')
    for k, col, mk in [(2, BLUE, 'o'), (3, ORANGE, 's'), (4, AQUA, '^')]:
        axes[1].plot(g['window_s'], g[f'window_sd_df{k}_pct'], color=col, marker=mk, label=f'mode {k}')
    for ax in axes:
        ax.set_xlabel('Window length (s)'); ax.set_xticks([10, 20, 30, 60])
    axes[0].set_ylabel('Accuracy (states)'); axes[0].set_ylim(0.4, 1.02)
    axes[1].set_ylabel('Within-state SD of Δf (%)')
    axes[0].set_title('(a) Localisation'); axes[1].set_title('(b) Frequency precision')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside upper center', ncol=3, columnspacing=1.0)
    axes[1].legend(loc='upper right')
    save(fig, 'fig_window_length')


def _pretty(name):
    import re
    sens = {1: '50', 2: '72', 3: '94', 4: '116'}
    m = re.match(r'fdd_rel_dphi(\d)_acc(\d)', name)
    if m:
        return f'Δφ{m.group(1)} at {sens[int(m.group(2))]} cm'
    m = re.match(r'fdd_rel_df(\d)', name)
    if m:
        return f'Δf{m.group(1)}'
    m = re.match(r'fdd_rel_dzeta(\d)', name)
    if m:
        return f'Δζ{m.group(1)}'
    m = re.match(r'fdd_rel_mac(\d)', name)
    if m:
        return f'MAC{m.group(1)}'
    m = re.match(r'rms_ratio_acc(\d)_to_acc1', name)
    if m:
        return f'RMS ratio {sens[int(m.group(1))]}/50 cm'
    m = re.match(r'acc(\d)_(.*)', name)
    if m:
        what = m.group(2).replace('_hz', '').replace('_', ' ').replace('spectral ', 'spec. ')
        what = 'signal mean' if what == 'mean' else what
        return f'{what} ({sens[int(m.group(1))]} cm)'
    m = re.match(r'corr_acc(\d)_acc(\d)', name)
    if m:
        return f'corr. {sens[int(m.group(1))]}/{sens[int(m.group(2))]} cm'
    return name


def fig_importance():
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.1), layout='constrained')
    for ax, (fn, title, col) in zip(axes, [('taskB_rf_importance_fdd.csv', '(a) FDD relative + drift', BLUE),
                                           ('taskB_rf_importance_generic.csv', '(b) Proposal (generic)', ORANGE)]):
        s = pd.read_csv(T / fn, index_col=0)['importance'].head(10)[::-1]
        ax.barh([_pretty(n) for n in s.index], s.values, color=col, height=0.65)
        ax.set_xlabel('Impurity importance'); ax.set_title(title); ax.grid(axis='y', visible=False)
        ax.tick_params(axis='y', length=0)
    save(fig, 'fig_rf_importance')


def fig_fdd_validation():
    v = pd.read_csv(T / 'fdd_validation_states.csv')
    ch = v[v.is_reference == 0]
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.6), layout='constrained')
    for ax, k in zip(axes, (2, 3, 4)):
        for d, col, mk in [(1, BLUE, 'o'), (2, ORANGE, 's'), (3, AQUA, '^')]:
            g = ch[ch.day == d]
            ax.scatter(g[f'auth_rel{k}'], g[f'mine_rel{k}'], color=col, marker=mk, s=20, edgecolor='white',
                       linewidth=0.4, label=f'day {d}', zorder=3)
        lo = min(ch[f'auth_rel{k}'].min(), ch[f'mine_rel{k}'].min()) - 0.4
        ax.plot([lo, 0.8], [lo, 0.8], color=GREY, lw=0.8, zorder=2)
        ax.set_xlim(lo, 0.8); ax.set_ylim(lo, 0.8)
        ax.set_title(f'Mode {k}'); ax.set_xlabel('Published shift (%)')
    axes[0].set_ylabel('FDD shift (%)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside upper center', ncol=3)
    save(fig, 'fig_fdd_validation')


def fig_mode_shapes():
    from scipy import linalg
    from src.datasets import load_features
    from src.fdd import real_mode_shape
    from src.physics import FEBeam
    fe = FEBeam('data/raw/CantileverBeam/Data/BeamData/LiveBeamData.mat')
    _, V = linalg.eigh(fe.K, fe.M, subset_by_index=[0, 5])
    dofs = [(node - 6 - 1) * 2 for node in (51, 73, 95, 117)]
    fe_shapes = {k + 1: real_mode_shape(V[dofs, k].astype(complex)) for k in range(6)}
    df = load_features(30)
    ref = df[df.is_reference == 1]
    fig, axes = plt.subplots(1, 5, figsize=(W, 2.7), sharey=True, layout='constrained')
    for ax, k in zip(axes, range(2, 7)):
        Vm = ref[[f'fdd_phi{k}_acc{c}' for c in range(1, 5)]].to_numpy()
        Vm = Vm * np.sign(Vm @ fe_shapes[k])[:, None]
        mean = Vm.mean(0); mean /= np.linalg.norm(mean)
        mac = float((mean @ fe_shapes[k]) ** 2)
        ax.plot([1, 2, 3, 4], fe_shapes[k], color=YELLOW, marker='D', ls='--', label='FE model')
        ax.plot([1, 2, 3, 4], mean, color=BLUE, marker='o', ls='-', label='FDD (references)')
        ax.axhline(0, color='#9c9c9c', lw=0.6)
        ax.set_title(f'Mode {k}\nMAC {mac:.3f}', loc='center'); ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel('Sensor')
    axes[0].set_ylabel('Unit mode shape')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside upper center', ncol=2)
    save(fig, 'fig_mode_shapes')


def main():
    for f in (fig_setup_design, fig_spectra, fig_fingerprints, fig_geometry, fig_accuracy_by_mass, fig_confusions,
              fig_detection, fig_validation_curves, fig_learning_curves, fig_sensors, fig_window_length,
              fig_importance, fig_fdd_validation, fig_mode_shapes):
        f()
        print('ok', f.__name__, flush=True)


if __name__ == '__main__':
    main()
