"""Leave-one-mass-out (LOMO) localisation: train on seven mass values, test on the held-out one.

There are 8 folds (1, 2.5, 5, 10, 15, 20, 25, 50 g); the 15 g and 20 g folds contain only the 40 and 60 cm
states, so accuracy is pooled over all 34 held-out states and reported per mass, not averaged per fold.
"""
from pathlib import Path
import argparse, sys, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings('ignore')
from src.cv import run_cv, run_fe_cv, run_physcurve_cv
from src.datasets import SPECS_B, fe_table, load_features, task_b_frame
from src.evaluation import acc_fn, bootstrap_ci, f1_fn, localisation_metrics, per_mass_accuracy
from src.features import fdd_shift_cols
from src.models import ML_MODELS

T, F = Path('results/tables'), Path('results/figures')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-jobs', type=int, default=8)
    args = ap.parse_args()
    T.mkdir(parents=True, exist_ok=True); F.mkdir(parents=True, exist_ok=True)
    B = task_b_frame(load_features(30))
    shift = fdd_shift_cols(B.columns)
    preds = []
    for name in ('generic (proposal)', 'FDD relative', 'FDD relative + drift', 'FDD shift direction + drift',
                 'generic + FDD relative + drift'):
        for model in ML_MODELS:
            p = run_cv(B, 'position_cm', SPECS_B[name], model, protocol='lomo', nested=True, n_jobs=args.n_jobs)
            preds.append(p)
            print(f'[LOMO] {name:32s} {model:18s} acc={acc_fn(p):.3f}', flush=True)
    table, pos, mass = fe_table()
    preds += [run_physcurve_cv(B, shift, drift=False, protocol='lomo'), run_physcurve_cv(B, shift, drift=True, protocol='lomo')]
    for modes in ((2, 3, 4), (1, 2, 3, 4)):
        for d in (False, True):
            preds.append(run_fe_cv(B, shift, table, pos, mass, modes=modes, drift=d, protocol='lomo'))
    rows = []
    for p in preds:
        m = localisation_metrics(p)
        m.update({'features': p['features'].iloc[0], 'model': p['model'].iloc[0],
                  'acc_ci': '[%.2f, %.2f]' % bootstrap_ci(p, acc_fn), 'f1_ci': '[%.2f, %.2f]' % bootstrap_ci(p, f1_fn)})
        m.update({f'acc_{k:g}g': v for k, v in per_mass_accuracy(p).items()})
        rows.append(m)
    res = pd.DataFrame(rows)
    lead = ['features', 'model', 'accuracy', 'acc_ci', 'f1_macro', 'f1_ci', 'mean_abs_error_cm']
    res = res[lead + [c for c in res.columns if c.startswith('acc_') and c.endswith('g')]]
    res.to_csv(T / 'lomo_metrics.csv', index=False)
    pd.concat(preds, ignore_index=True).to_csv(T / 'lomo_predictions.csv', index=False)
    print(res.round(3).to_string(index=False))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    pick = [('generic (proposal)', res[res.features == 'generic (proposal)'].sort_values('accuracy').iloc[-1]['model']),
            ('FDD relative + drift', res[res.features == 'FDD relative + drift'].sort_values('accuracy').iloc[-1]['model']),
            ('FDD shift direction + drift', res[res.features == 'FDD shift direction + drift'].sort_values('accuracy').iloc[-1]['model']),
            ('shifts', 'physics curve'), ('shifts', 'FE model (modes 234)')]
    allp = pd.concat(preds, ignore_index=True)
    for f_, m_ in pick:
        s = per_mass_accuracy(allp[(allp.features == f_) & (allp.model == m_)])
        ax.plot(s.index, s.values, marker='o', label=f'{f_}, {m_}')
    ax.set_xscale('log'); ax.set_xticks([1, 2.5, 5, 10, 15, 20, 25, 50]); ax.set_xticklabels(['1', '2.5', '5', '10', '15', '20', '25', '50'])
    ax.set_xlabel('Held-out mass (g)'); ax.set_ylabel('State-level accuracy'); ax.set_ylim(-0.05, 1.05)
    ax.axhline(0.2, color='grey', ls=':', lw=1); ax.legend(fontsize=7); ax.set_title('Leave-one-mass-out localisation')
    fig.tight_layout(); fig.savefig(F / 'lomo_accuracy_by_mass.png', dpi=200); plt.close(fig)


if __name__ == '__main__':
    main()
