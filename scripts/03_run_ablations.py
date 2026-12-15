"""Ablations for localisation (task B), all with leave-one-state-out and state-level accuracy.
Logistic regression is tuned by nested CV; the random forest uses its default settings (unlimited depth) here.

1. Sensor information: FDD features from every subset of the four accelerometers (15 subsets) and the
   proposal features from single sensors / leave-one-sensor-out; greedy forward selection path.
2. Model complexity: validation curves for logistic-regression C, random-forest depth and the number
   of boosting iterations, with in-sample (training) accuracy for comparison.
3. Window length: 10/20/30/60 s windows (frequency resolution vs number of windows).
"""
from pathlib import Path
import argparse, sys, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings('ignore')
from src.cv import FeatureSpec, run_cv, run_physcurve_cv, prepare
from src.datasets import SPECS_B, load_features, task_b_frame
from src.evaluation import acc_fn
from src.features import fdd_rel_cols, fdd_shift_cols, generic_cols, META_COLUMNS
from src.models import make_model
from src.reference import add_reference_relative

T, F = Path('results/tables'), Path('results/figures')
SUBSETS = ['1', '2', '3', '4', '12', '13', '14', '23', '24', '34', '123', '124', '134', '234', '1234']


def sensor_frame(df):
    S = pd.read_csv('data/processed/features_sensors_w30.csv')
    base_cols = list(META_COLUMNS) + [c for c in df.columns if c.startswith('fdd_')]
    m = df[base_cols].merge(S, on=['state_id', 'window_idx'], how='inner')
    m = m.rename(columns={c: c.replace('fdd_', 'fddS1234_', 1) for c in m.columns if c.startswith('fdd_')})
    out, extra = None, []
    for sub in SUBSETS:
        p = f'fddS{sub}'
        r = add_reference_relative(m, prefix=p, baseline_part='any', with_state_f1=False)
        if out is None:
            out = r[list(META_COLUMNS)]
        extra.append(r[[c for c in r.columns if c.startswith(f'{p}_rel_')]])
    out = pd.concat([out] + extra, axis=1)
    out = out[out['is_reference'] == 0].reset_index(drop=True)
    out['position_cm'] = out['position_cm'].astype(int)
    return out


def sensor_ablation(df, n_jobs):
    Bs = sensor_frame(df)
    rows = []
    for sub in SUBSETS:
        p = f'fddS{sub}'
        spec = FeatureSpec(f'FDD relative + drift, sensors {sub}', lambda c, p=p: fdd_rel_cols(c, prefix=p),
                           drift_cols=lambda c, p=p: fdd_rel_cols(c, prefix=p))
        for model in ('logistic', 'random_forest'):
            pr = run_cv(Bs, 'position_cm', spec, model, nested=(model == 'logistic'), n_jobs=n_jobs)
            rows.append({'family': 'FDD relative + drift (modes 2-6)', 'sensors': sub, 'n_sensors': len(sub),
                         'model': model, 'accuracy': acc_fn(pr)})
        pr = run_physcurve_cv(Bs, fdd_shift_cols(Bs.columns, prefix=p), drift=False)
        rows.append({'family': 'frequency shifts only (modes 2-6)', 'sensors': sub, 'n_sensors': len(sub),
                     'model': 'physics curve', 'accuracy': acc_fn(pr)})
        print(rows[-3:], flush=True)
    B = task_b_frame(df)
    for sub in SUBSETS:
        sensors = tuple(int(ch) for ch in sub)
        spec = FeatureSpec(f'generic, sensors {sub}', lambda c, s=sensors: generic_cols(c, s))
        for model in ('logistic', 'random_forest'):
            pr = run_cv(B, 'position_cm', spec, model, nested=(model == 'logistic'), n_jobs=n_jobs)
            rows.append({'family': 'generic (proposal)', 'sensors': sub, 'n_sensors': len(sub), 'model': model,
                         'accuracy': acc_fn(pr)})
        print(rows[-2:], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(T / 'ablation_sensors.csv', index=False)
    # greedy forward selection path (descriptive: chosen with LOSO accuracy itself)
    paths = []
    for (fam, model), g in res.groupby(['family', 'model']):
        acc = g.set_index('sensors')['accuracy']
        chosen = ''
        for size in range(1, 5):
            cands = [s for s in acc.index if len(s) == size and set(chosen) <= set(s)]
            best = max(cands, key=lambda s: acc[s])
            chosen = best
            paths.append({'family': fam, 'model': model, 'n_sensors': size, 'sensors': best, 'accuracy': acc[best]})
    pd.DataFrame(paths).to_csv(T / 'ablation_sensors_greedy.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, fam in zip(axes, res['family'].unique()):
        g = res[res['family'] == fam]
        for model, gm in g.groupby('model'):
            x = gm['n_sensors'] + {'logistic': -0.08, 'random_forest': 0.08, 'physics curve': 0.0}[model]
            ax.scatter(x, gm['accuracy'], label=model, s=22)
            best = gm.groupby('n_sensors')['accuracy'].max()
            ax.plot(best.index, best.values, lw=1)
        ax.set_title(fam, fontsize=10); ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel('Number of accelerometers')
        ax.axhline(0.2, color='grey', ls=':', lw=1); ax.legend(fontsize=8)
    axes[0].set_ylabel('State-level accuracy (LOSO)')
    fig.suptitle('Sensor ablation: every subset of the four accelerometers (line = best subset per size)')
    fig.tight_layout(); fig.savefig(F / 'ablation_sensors.png', dpi=200); plt.close(fig)


def complexity(df, n_jobs):
    B = task_b_frame(df)
    grids = {'logistic': ('C', [1e-3, 1e-2, 1e-1, 1, 10, 100, 1000]),
             'random_forest': ('max_depth', [1, 2, 3, 4, 6, 8, None]),
             'gradient_boosting': ('max_iter', [5, 10, 25, 50, 100, 200])}
    rows = []
    for spec_name in ('generic (proposal)', 'FDD relative + drift'):
        spec = SPECS_B[spec_name]
        for model, (param, values) in grids.items():
            for v in values:
                params = {param: v}
                if model == 'gradient_boosting':
                    params.update({'learning_rate': 0.1, 'max_depth': 3})
                pr = run_cv(B, 'position_cm', spec, model, nested=False, n_jobs=n_jobs, params=params)
                Xa, _ = prepare(B, B, spec)
                fit = make_model(model, params).fit(Xa, B['position_cm'])
                tr = pd.DataFrame({'state_id': B['state_id'], 'pred': fit.predict(Xa)})
                train_acc = float((tr.groupby('state_id')['pred'].agg(lambda s: s.mode()[0]) ==
                                   B.groupby('state_id')['position_cm'].first()).mean())
                rows.append({'features': spec_name, 'model': model, 'param': param, 'value': str(v),
                             'loso_accuracy': acc_fn(pr), 'train_accuracy': train_acc})
            print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(T / 'ablation_model_complexity.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, model in zip(axes, grids):
        for spec_name, g in res[res['model'] == model].groupby('features'):
            x = np.arange(len(g))
            ax.plot(x, g['loso_accuracy'], marker='o', label=f'{spec_name} (LOSO)')
            ax.plot(x, g['train_accuracy'], ls='--', alpha=0.6, label=f'{spec_name} (training)')
            ax.set_xticks(x); ax.set_xticklabels(g['value'])
        ax.set_xlabel(grids[model][0]); ax.set_title(model); ax.set_ylim(0, 1.05); ax.legend(fontsize=7)
    axes[0].set_ylabel('State-level accuracy')
    fig.tight_layout(); fig.savefig(F / 'ablation_model_complexity.png', dpi=200); plt.close(fig)


def window_length(n_jobs):
    rows = []
    for L in (10, 20, 30, 60):
        B = task_b_frame(load_features(L))
        prec = B.groupby('state_id')[['fdd_rel_df2', 'fdd_rel_df3', 'fdd_rel_df4']].std().median()
        for spec_name in ('generic (proposal)', 'FDD relative + drift'):
            for model in ('logistic', 'random_forest'):
                pr = run_cv(B, 'position_cm', SPECS_B[spec_name], model, nested=(model == 'logistic'), n_jobs=n_jobs)
                rows.append({'window_s': L, 'features': spec_name, 'model': model, 'accuracy': acc_fn(pr),
                             'windows_per_state': B.groupby('state_id').size().median(),
                             **{f'window_sd_{c[-3:]}_pct': v for c, v in prec.items()}})
        pr = run_physcurve_cv(B, fdd_shift_cols(B.columns), drift=False)
        rows.append({'window_s': L, 'features': 'shifts', 'model': 'physics curve', 'accuracy': acc_fn(pr),
                     'windows_per_state': B.groupby('state_id').size().median(),
                     **{f'window_sd_{c[-3:]}_pct': v for c, v in prec.items()}})
        print(rows[-5:], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(T / 'ablation_window_length.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for (f_, m_), g in res.groupby(['features', 'model']):
        axes[0].plot(g['window_s'], g['accuracy'], marker='o', label=f'{f_}, {m_}')
    axes[0].set_xlabel('Window length (s)'); axes[0].set_ylabel('State-level accuracy (LOSO)'); axes[0].legend(fontsize=7)
    g = res.drop_duplicates('window_s')
    for c in [c for c in res.columns if c.startswith('window_sd_')]:
        axes[1].plot(g['window_s'], g[c], marker='o', label=c.replace('window_sd_', 'mode ').replace('_pct', '').replace('df', ''))
    axes[1].set_xlabel('Window length (s)'); axes[1].set_ylabel('Median within-state SD of shift (%)'); axes[1].legend(fontsize=8)
    axes[1].set_title('Per-window frequency precision')
    fig.tight_layout(); fig.savefig(F / 'ablation_window_length.png', dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-jobs', type=int, default=8)
    ap.add_argument('--only', choices=['sensors', 'complexity', 'window'], default=None)
    args = ap.parse_args()
    T.mkdir(parents=True, exist_ok=True); F.mkdir(parents=True, exist_ok=True)
    df = load_features(30)
    if args.only in (None, 'sensors'):
        sensor_ablation(df, args.n_jobs)
    if args.only in (None, 'complexity'):
        complexity(df, args.n_jobs)
    if args.only in (None, 'window'):
        window_length(args.n_jobs)


if __name__ == '__main__':
    main()
