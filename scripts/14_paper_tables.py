"""LaTeX table bodies for the final paper (report/paper/tables/*.tex), generated from results/tables/*.csv.

Only the tabular environments are generated; captions and surrounding text live in report/paper/main.tex.
Nothing is re-computed except simple counts (e.g. states detected = rate x 34).
"""
from pathlib import Path
import sys
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import load_features, task_b_frame
from src.features import cross_cols, fdd_abs_cols, fdd_rel_cols, generic_cols, spectral_cols, time_cols

T, OUT = Path('results/tables'), Path('report/paper/tables')
MODEL = {'logistic': 'logistic regression', 'random_forest': 'random forest', 'gradient_boosting': 'gradient boosting',
         'mahalanobis': 'Mahalanobis', 'one_class_svm': 'one-class SVM', 'isolation_forest': 'isolation forest',
         'lda': 'LDA', 'qda': 'QDA', 'physics curve': 'curve classifier',
         'physics curve + drift': '\\quad + drift correction', 'FE model (modes 234)': 'FE model-based, modes 2--4',
         'FE model (modes 234) + drift': '\\quad + drift correction', 'FE model (modes 1234)': 'FE model-based, modes 1--4',
         'FE model (modes 1234) + drift': '\\quad + drift correction', 'day-only baseline': 'day-only baseline'}
FEAT = {'time (proposal)': 'time-domain + cross-sensor (proposal)', 'spectral (proposal)': 'spectral (proposal)',
        'generic (proposal)': 'all generic (proposal)', 'FDD absolute': 'FDD absolute', 'FDD relative': 'FDD relative',
        'FDD relative + drift': 'FDD relative + drift corr.',
        'FDD shift direction + drift': 'FDD shift direction + drift corr.',
        'generic + FDD relative + drift': 'generic + FDD relative + drift corr.'}


SHORT = {'time (proposal)': 'time + cross-sensor (proposal)', 'spectral (proposal)': 'spectral (proposal)',
         'generic (proposal)': 'generic (proposal)', 'FDD absolute': 'FDD absolute', 'FDD relative': 'FDD relative',
         'FDD relative + drift': 'FDD relative + drift', 'FDD shift direction + drift': 'FDD direction + drift',
         'shifts': 'FDD shifts', 'FDD shifts (6 raw)': 'FDD shifts (6 raw $\\Delta f$)',
         'FDD shifts (6 raw) + drift': 'FDD shifts (6 raw $\\Delta f$) + drift'}
SHORTM = {'logistic': 'LR', 'random_forest': 'RF', 'gradient_boosting': 'GB', 'physics curve': 'curve classifier',
          'FE model (modes 1234)': 'FE model, modes 1--4', 'FE model (modes 234)': 'FE model, modes 2--4'}


def f2(x):
    return '--' if pd.isna(x) else f'{x:.2f}'


def ci(s):
    return s.replace('[', '[').replace(', ', ',\\,')


def write(name, lines):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{name}.tex').write_text('\n'.join(lines) + '\n')
    print('wrote', name)


def tab_ml():
    m = pd.read_csv(T / 'taskB_loso_metrics.csv').set_index(['features', 'model'])
    cols = list(task_b_frame(load_features(30)).columns)
    p = {'time (proposal)': len(time_cols(cols) + cross_cols(cols)), 'spectral (proposal)': len(spectral_cols(cols)),
         'generic (proposal)': len(generic_cols(cols)), 'FDD absolute': len(fdd_abs_cols(cols)),
         'FDD relative': len(fdd_rel_cols(cols)), 'FDD relative + drift': len(fdd_rel_cols(cols)),
         'FDD shift direction + drift': 6, 'generic + FDD relative + drift': len(generic_cols(cols) + fdd_rel_cols(cols))}
    best = max(m.loc[(f, mo), 'accuracy'] for f in FEAT for mo in ('logistic', 'random_forest', 'gradient_boosting'))
    L = ['\\begin{tabular}{@{}lrccc@{}}', '\\toprule',
         'Feature set & $p$ & Logistic regression & Random forest & Gradient boosting \\\\', '\\midrule']
    for i, f in enumerate(FEAT):
        if i == 3:
            L.append('\\addlinespace')
        cells = []
        for mo in ('logistic', 'random_forest', 'gradient_boosting'):
            a = m.loc[(f, mo)]
            s = f"{f2(a['accuracy'])} {ci(a['acc_ci'])}"
            cells.append(f'\\textbf{{{s}}}' if abs(a['accuracy'] - best) < 1e-9 else s)
        L.append(f'{FEAT[f]} & {p[f]} & ' + ' & '.join(cells) + ' \\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    write('tab_ml', L)


def tab_physics():
    m = pd.read_csv(T / 'taskB_loso_metrics.csv')
    rows = [('shifts', 'physics curve', 'FDD shifts, modes 1--6'), ('shifts', 'physics curve + drift', ''),
            ('shifts', 'FE model (modes 234)', 'FDD shifts, modes 2--4'), ('shifts', 'FE model (modes 234) + drift', ''),
            ('shifts', 'FE model (modes 1234)', 'FDD shifts, modes 1--4'), ('shifts', 'FE model (modes 1234) + drift', ''),
            ('published shifts (modes 2-4)', 'physics curve', 'published shifts, modes 2--4'),
            ('published shifts (modes 2-4)', 'physics curve + drift', ''),
            ('published shifts (modes 2-4)', 'FE model (modes 234)', 'published shifts, modes 2--4'),
            ('published shifts (modes 2-4)', 'FE model (modes 234) + drift', ''),
            ('measurement day', 'day-only baseline', 'measurement day only')]
    L = ['\\begin{tabular}{@{}llcc@{}}', '\\toprule', 'Input & Model & Accuracy [95\\% CI] & MAE (cm) \\\\', '\\midrule']
    for f, mo, lab in rows:
        a = m[(m.features == f) & (m.model == mo)].iloc[0]
        acc = f"{f2(a['accuracy'])} {ci(a['acc_ci'])}"
        if f == 'shifts' and mo == 'physics curve':
            acc = f'\\textbf{{{acc}}}'
        mlab = MODEL[mo] if not mo.startswith('FE model (') or mo.endswith('drift') else 'FE model-based (no training)'
        L.append(f"{lab} & {mlab} & {acc} & {a['mean_abs_error_cm']:.1f} \\\\")
    L += ['\\bottomrule', '\\end{tabular}']
    write('tab_physics', L)


def tab_perm():
    p = pd.read_csv(T / 'taskB_permutation_tests.csv')
    names = {('generic (proposal)', 'random_forest'): 'Generic (proposal), RF',
             ('FDD relative + drift', 'logistic'): 'FDD relative + drift, LR',
             ('shifts', 'physics curve'): 'FDD shifts, curve classifier'}
    L = ['\\begin{tabular}{@{}lccccc@{}}', '\\toprule',
         ' & & \\multicolumn{2}{c}{Within-day null} & \\multicolumn{2}{c}{Global null} \\\\',
         '\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}',
         'Model (permutations) & Observed & mean / 95th pct. & $p$ & mean / 95th pct. & $p$ \\\\', '\\midrule']
    for (f, mo), lab in names.items():
        w = p[(p.features == f) & (p.model == mo) & (p.permutation == 'within day')].iloc[0]
        g = p[(p.features == f) & (p.model == mo) & (p.permutation == 'global')].iloc[0]
        L.append(f"{lab} ({int(w['n_perm'])}) & {f2(w['observed_acc'])} & {f2(w['null_mean'])} / {f2(w['null_95'])} & "
                 f"{w['p_value']:.3f} & {f2(g['null_mean'])} / {f2(g['null_95'])} & {g['p_value']:.3f} \\\\")
    L += ['\\bottomrule', '\\end{tabular}']
    write('tab_perm', L)


def tab_detection():
    a = pd.read_csv(T / 'taskA_loso_metrics.csv')
    fe = {'generic (proposal)': 'generic (proposal)', 'FDD absolute': 'FDD absolute', 'FDD relative': 'FDD relative'}
    L = ['\\begin{tabular}{@{}llccccc@{}}', '\\toprule',
         ' & & & & & \\multicolumn{2}{c}{False alarms} \\\\', '\\cmidrule(l){6-7}',
         'Features & Detector & AUC [95\\% CI] & Bal.\\ acc. & Detected & same day & cross day \\\\', '\\midrule']
    for i, f in enumerate(fe):
        if i:
            L.append('\\addlinespace')
        for mo in ('logistic', 'random_forest', 'gradient_boosting', 'mahalanobis', 'one_class_svm', 'isolation_forest'):
            r = a[(a.features == f) & (a.model == mo)].iloc[0]
            det = f"{int(round(r['detection_rate'] * 34))}/34"
            cd = r['false_alarms_cross_day_ref'] if isinstance(r['false_alarms_cross_day_ref'], str) else '--'
            ba = f2(r['balanced_accuracy'])
            if f == 'FDD relative' and mo == 'one_class_svm':
                ba = f'\\textbf{{{ba}}}'
            L.append(f"{fe[f] if mo == 'logistic' else ''} & {MODEL[mo]} & {f2(r['auc'])} {ci(r['auc_ci'])} & {ba} & "
                     f"{det} & {r['false_alarms_ref']} & {cd} \\\\")
    L += ['\\bottomrule', '\\end{tabular}']
    write('tab_detection', L)


def tab_ratio():
    r = pd.read_csv(T / 'taskA_shift_to_session_offset_ratio.csv').set_index('position_cm')
    L = ['\\begin{tabular}{@{}lcccccccc@{}}', '\\toprule',
         'Position & 1\\,g & 2.5\\,g & 5\\,g & 10\\,g & 15\\,g & 20\\,g & 25\\,g & 50\\,g \\\\', '\\midrule']
    for p, row in r.iterrows():
        cells = []
        for v in row.values:
            if pd.isna(v):
                cells.append('--')
            else:
                s = f'{v:.1f}'
                cells.append(f'\\textbf{{{s}}}' if v >= 2 else s)
        L.append(f'{p}\\,cm & ' + ' & '.join(cells) + ' \\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    write('tab_ratio', L)


def tab_sensors():
    s = pd.read_csv(T / 'ablation_sensors.csv')
    rows = [('frequency shifts only (modes 2-6)', 'physics curve', 'Frequency shifts, curve classifier'),
            ('FDD relative + drift (modes 2-6)', 'logistic', 'FDD relative + drift corr., LR'),
            ('FDD relative + drift (modes 2-6)', 'random_forest', 'FDD relative + drift corr., RF'),
            ('generic (proposal)', 'logistic', 'All generic (proposal), LR'),
            ('generic (proposal)', 'random_forest', 'All generic (proposal), RF')]
    L = ['\\begin{tabular}{@{}lccccc@{}}', '\\toprule',
         'Features, model & Best 1 & Best 2 & Best 3 & All 4 & Worst 1 \\\\', '\\midrule']
    for fam, mo, lab in rows:
        g = s[(s.family == fam) & (s.model == mo)]
        best = g.groupby('n_sensors')['accuracy'].max()
        worst1 = g[g.n_sensors == 1]['accuracy'].min()
        L.append(f'{lab} & ' + ' & '.join(f2(best[k]) for k in (1, 2, 3, 4)) + f' & {f2(worst1)} \\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    write('tab_sensors', L)


def tab_lomo():
    lm = pd.read_csv(T / 'lomo_metrics.csv')
    lp = pd.read_csv(T / 'lomo_predictions.csv')
    lo = pd.read_csv(T / 'taskB_loso_metrics.csv')
    rows = [('generic (proposal)', 'logistic'), ('generic (proposal)', 'gradient_boosting'), ('FDD relative', 'logistic'),
            ('FDD relative + drift', 'logistic'), ('FDD shift direction + drift', 'random_forest'),
            ('shifts', 'physics curve'), ('shifts', 'FE model (modes 1234)')]
    L = ['\\begin{tabular}{@{}llcccccc@{}}', '\\toprule',
         'Features & Model & LOMO [95\\% CI] & LOSO & 1\\,g & 2.5\\,g & 5\\,g & 10--50\\,g \\\\', '\\midrule']
    for f, mo in rows:
        r = lm[(lm.features == f) & (lm.model == mo)].iloc[0]
        loso = lo[(lo.features == f) & (lo.model == mo)]['accuracy'].iloc[0]
        g = lp[(lp.features == f) & (lp.model == mo)]
        ok = g['pred'].astype(float) == g['true'].astype(float)
        cnt = []
        for sel in (g.mass_g == 1, g.mass_g == 2.5, g.mass_g == 5, g.mass_g >= 10):
            cnt.append(f'{int(ok[sel].sum())}/{int(sel.sum())}')
        feat = SHORT.get(f, f)
        model = SHORTM.get(mo, mo)
        acc = f"{f2(r['accuracy'])} {ci(r['acc_ci'])}"
        if r['accuracy'] == 1.0:
            acc = f'\\textbf{{{acc}}}'
        L.append(f'{feat} & {model} & {acc} & {f2(loso)} & ' + ' & '.join(cnt) + ' \\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    write('tab_lomo', L)


def tab_iid():
    d = pd.read_csv(T / 'assump_iid_leakage.csv')
    L = ['\\begin{tabular}{@{}llcccc@{}}', '\\toprule',
         ' & & \\multicolumn{3}{c}{Window-level accuracy} & State-level \\\\', '\\cmidrule(lr){3-5}\\cmidrule(l){6-6}',
         'Features & Model & random 5-fold & grouped 5-fold & LOSO & LOSO \\\\', '\\midrule']
    for r in d.itertuples():
        L.append(f'{SHORT[r.features]} & {SHORTM[r.model]} & {f2(r.window_acc_random_5fold)} & '
                 f'{f2(r.window_acc_grouped_5fold)} & {f2(r.window_acc_loso)} & {f2(r.state_acc_loso)} \\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    write('tab_iid', L)


def tab_gauss():
    g = pd.read_csv(T / 'assump_gaussian_classifiers.csv')
    raw = pd.read_csv(T / 'assump_raw_shift_classifiers.csv')
    lr_raw = raw[raw.model == 'logistic'].set_index('features')['accuracy']
    raw = raw[raw.model != 'logistic'].copy()
    raw['acc_logistic'] = raw['features'].map(lr_raw)
    g = pd.concat([g, raw], ignore_index=True)
    L = ['\\begin{tabular}{@{}lccccc@{}}', '\\toprule',
         ' & & \\multicolumn{2}{c}{LDA (shared covariance)} & \\multicolumn{2}{c}{QDA (class covariances)} \\\\',
         '\\cmidrule(lr){3-4}\\cmidrule(l){5-6}',
         'Feature set & LR & accuracy & discordant, $p$ & accuracy & discordant, $p$ \\\\', '\\midrule']
    for f in ['time (proposal)', 'spectral (proposal)', 'generic (proposal)', 'FDD absolute', 'FDD relative',
              'FDD relative + drift', 'FDD shifts (6 raw)', 'FDD shifts (6 raw) + drift', 'FDD shift direction + drift']:
        if f == 'FDD absolute':
            L.append('\\addlinespace')
        a = g[(g.features == f) & (g.model == 'lda')].iloc[0]
        q = g[(g.features == f) & (g.model == 'qda')].iloc[0]
        cell = lambda r: f"{int(r['logistic_only_correct'])}/{int(r['gaussian_only_correct'])}, {r['p_vs_logistic']:.2f}"
        L.append(f"{SHORT[f]} & {f2(a['acc_logistic'])} & {f2(a['accuracy'])} & {cell(a)} & {f2(q['accuracy'])} & {cell(q)} \\\\")
    L += ['\\bottomrule', '\\end{tabular}']
    write('tab_gauss', L)


def tab_masscurve():
    m = pd.read_csv(T / 'assump_mass_curve_fit.csv')
    L = ['\\begin{tabular}{@{}lcccc@{}}', '\\toprule',
         ' & & \\multicolumn{3}{c}{Leave-one-state-out $R^2$ of the shift} \\\\', '\\cmidrule(l){3-5}',
         'Mode & Range of shifts (\\%) & linear + day & quadratic + day & quadratic, no day \\\\', '\\midrule']
    for k in range(1, 7):
        g = m[m['mode'] == k].set_index('model')
        r = [g.loc['linear in mass + day offsets', 'R2_loso'], g.loc['quadratic in mass + day offsets', 'R2_loso'],
             g.loc['quadratic in mass', 'R2_loso']]
        best = int(np.argmax(r))
        cells = [f'\\textbf{{{v:.2f}}}' if i == best else f'{v:.2f}' for i, v in enumerate(r)]
        L.append(f"{k} & {g['shift_range_pct'].iloc[0]:.1f} & " + ' & '.join(cells) + ' \\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    write('tab_masscurve', L)


def tab_normality():
    n = pd.read_csv(T / 'assump_within_state_normality.csv')
    L = ['\\begin{tabular}{@{}llccc@{}}', '\\toprule',
         'Feature family & Samples & Tests & $p<0.05$ & $p<0.001$ \\\\', '\\midrule']
    for _, r in n.iterrows():
        L.append(f"{r['family'].replace('2-6', '2--6')} & {r['sample']} & {r['n_tests']} & {100 * r['frac_p_below_0.05']:.0f}\\% & "
                 f"{100 * r['frac_p_below_0.001']:.0f}\\% \\\\")
    L += ['\\bottomrule', '\\end{tabular}']
    write('tab_normality', L)


def tab_fddval():
    v = pd.read_csv(T / 'fdd_validation_summary.csv').set_index('mode')
    mac = pd.read_csv(T / 'mode_shape_mac_fdd_vs_fe.csv').set_index('mode')['MAC_FDD_vs_FE']
    approx = {2: '13.9', 3: '33.8', 4: '63.7', 5: '100', 6: '163'}
    L = ['\\begin{tabular}{@{}lccccccc@{}}', '\\toprule',
         ' & \\multicolumn{3}{c}{FDD $-$ published frequency} & Median & \\multicolumn{2}{c}{Shift vs published} & MAC \\\\',
         '\\cmidrule(lr){2-4}\\cmidrule(lr){6-7}',
         'Mode & mean (Hz) & mean (\\%) & SD (Hz) & window SD (Hz) & corr. & RMSE (\\%) & FDD vs FE \\\\', '\\midrule']
    for k in range(2, 7):
        if k in v.index:
            r = v.loc[k]
            L.append(f"{k} ({approx[k]}\\,Hz) & {r['bias_hz']:+.3f} & {r['bias_pct']:+.2f} & {r['sd_diff_hz']:.3f} & "
                     f"{r['median_window_sd_hz']:.3f} & {r['corr_rel_shift']:.4f} & {r['rmse_rel_shift_pct']:.2f} & {mac[k]:.3f} \\\\")
        else:
            L.append(f"{k} ({approx[k]}\\,Hz) & -- & -- & -- & -- & -- & -- & {mac[k]:.3f} \\\\")
    L += ['\\bottomrule', '\\end{tabular}']
    write('tab_fddval', L)


def tab_offsets():
    o = pd.read_csv(T / 'session_offsets_same_day_reference.csv', index_col=0)
    L = ['\\begin{tabular}{@{}lcccccc@{}}', '\\toprule',
         'Day & mode 1 & mode 2 & mode 3 & mode 4 & mode 5 & mode 6 \\\\', '\\midrule']
    for d, row in o.iterrows():
        L.append(f'{d} & ' + ' & '.join(f'${v:+.2f}$' for v in row.values) + ' \\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    write('tab_offsets', L)


def main():
    for f in (tab_ml, tab_physics, tab_perm, tab_detection, tab_ratio, tab_sensors, tab_lomo, tab_iid, tab_gauss,
              tab_masscurve, tab_normality, tab_fddval, tab_offsets):
        f()


if __name__ == '__main__':
    main()
