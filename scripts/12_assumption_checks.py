"""Checks of the i.i.d. and parametric assumptions behind the models (window length 30 s, Task B).

1. Gaussian generative classifiers: LDA (shared, shrunk covariance) and QDA (one covariance per class),
   nested leave-one-state-out exactly like the other classifiers, and McNemar tests against logistic
   regression on the same features.
2. What treating windows as i.i.d. would do: random window-level 5-fold CV vs state-grouped 5-fold CV
   vs leave-one-state-out, all with the same fixed default hyperparameters.
3. Distributional diagnostics:
   a. within-state window distributions (Shapiro-Wilk) per feature family;
   b. class-conditional geometry of the state-mean frequency shifts (one ray per position);
   c. leave-one-state-out fit of linear vs quadratic mass curves (the physics-informed model's assumption).

Outputs (results/tables): assump_gaussian_classifiers.csv, assump_gaussian_predictions.csv,
assump_raw_shift_classifiers.csv (LR/LDA/QDA on the six raw shifts), assump_iid_leakage.csv,
assump_within_state_normality.csv, assump_class_geometry.csv, assump_state_ray_cosine*.csv,
assump_mass_curve_fit.csv, state_mean_shifts.csv, reference_window_counts.csv
"""
from pathlib import Path
import os, sys, time, warnings
os.environ.setdefault('PYTHONWARNINGS', 'ignore')
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings('ignore')
from scipy.stats import shapiro
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from src.cv import FeatureSpec, prepare, run_cv
from src.datasets import SPECS_B, load_features, task_a_frame, task_b_frame
from src.evaluation import acc_fn, bootstrap_ci, f1_fn, localisation_metrics, mcnemar_exact
from src.features import (cross_cols, fdd_rel_cols, fdd_shift_cols, generic_cols, spectral_cols, time_cols)
from src.models import DEFAULTS, make_model

T = Path('results/tables')
POS = [40, 60, 80, 100, 120]
SEED = 5730


# ----------------------------------------------------------------------------------------------- 1
def gaussian_classifiers(B):
    lr = pd.read_csv(T / 'taskB_loso_predictions.csv')
    lr = lr[(lr['model'] == 'logistic') & (lr['protocol'] == 'loso')]
    rows, preds = [], []
    for name in ['time (proposal)', 'spectral (proposal)', 'generic (proposal)', 'FDD absolute', 'FDD relative',
                 'FDD relative + drift', 'FDD shift direction + drift']:
        for model in ('lda', 'qda'):
            t0 = time.time()
            p = run_cv(B, 'position_cm', SPECS_B[name], model, nested=True, n_jobs=8)
            preds.append(p)
            m = localisation_metrics(p)
            a = lr[lr['features'] == name].set_index('state_id').sort_index()
            b = p.set_index('state_id').sort_index()
            mc = mcnemar_exact((a['pred'] == a['true']).to_numpy(), (b['pred'] == b['true']).to_numpy())
            rows.append({'features': name, 'model': model, 'accuracy': m['accuracy'],
                         'acc_ci': '[%.2f, %.2f]' % bootstrap_ci(p, acc_fn), 'f1_macro': m['f1_macro'],
                         'mean_abs_error_cm': m['mean_abs_error_cm'], 'acc_logistic': acc_fn(a),
                         'logistic_only_correct': mc['a_only_correct'], 'gaussian_only_correct': mc['b_only_correct'],
                         'p_vs_logistic': mc['p_value'], 'params_chosen': p['params'].value_counts().to_dict()})
            print(f'[gauss] {name:30s} {model} acc={m["accuracy"]:.3f} {rows[-1]["acc_ci"]} vs LR {acc_fn(a):.3f} '
                  f'({mc["a_only_correct"]} vs {mc["b_only_correct"]}, p={mc["p_value"]:.3f}) {time.time()-t0:.0f}s',
                  flush=True)
    pd.DataFrame(rows).to_csv(T / 'assump_gaussian_classifiers.csv', index=False)
    pd.concat(preds, ignore_index=True).to_csv(T / 'assump_gaussian_predictions.csv', index=False)


# ----------------------------------------------------------------------------------------------- 1b
def raw_shift_models(B):
    """LR, LDA and QDA on the six raw frequency shifts only (no damping / MAC / mode shapes), with and
    without drift correction: separates the effect of the ray geometry from that of the dimension."""
    specs = {'FDD shifts (6 raw)': FeatureSpec('FDD shifts (6 raw)', fdd_shift_cols),
             'FDD shifts (6 raw) + drift': FeatureSpec('FDD shifts (6 raw) + drift', fdd_shift_cols,
                                                      drift_cols=fdd_shift_cols)}
    rows, preds = [], []
    for name, spec in specs.items():
        res = {m: run_cv(B, 'position_cm', spec, m, nested=True, n_jobs=8) for m in ('logistic', 'lda', 'qda')}
        a = res['logistic'].set_index('state_id').sort_index()
        for m, p in res.items():
            preds.append(p)
            b = p.set_index('state_id').sort_index()
            mc = mcnemar_exact((a['pred'] == a['true']).to_numpy(), (b['pred'] == b['true']).to_numpy())
            rows.append({'features': name, 'model': m, 'accuracy': acc_fn(p),
                         'acc_ci': '[%.2f, %.2f]' % bootstrap_ci(p, acc_fn), 'acc_logistic': acc_fn(a),
                         'logistic_only_correct': mc['a_only_correct'], 'gaussian_only_correct': mc['b_only_correct'],
                         'p_vs_logistic': mc['p_value'], 'params_chosen': p['params'].value_counts().to_dict(),
                         'errors': ', '.join(f"{r.state_id}->{r.pred}" for r in p.itertuples() if r.pred != r.true)})
            print('[raw]', {k: v for k, v in rows[-1].items() if k != 'params_chosen'}, flush=True)
    pd.DataFrame(rows).to_csv(T / 'assump_raw_shift_classifiers.csv', index=False)
    pd.concat(preds, ignore_index=True).to_csv(T / 'assump_raw_shift_predictions.csv', index=False)


def state_ray_cosine():
    """Cosine between each state's mean shift vector and the ray of its position fitted on the OTHER states."""
    S = pd.read_csv(T / 'state_mean_shifts.csv')
    shift = [f'fdd_rel_df{k}' for k in range(1, 7)]
    rows = []
    for p, g in S.groupby('position_cm'):
        X = g[shift].to_numpy(float)
        for i, (sid, m) in enumerate(zip(g['state_id'], g['mass_g'])):
            v = np.linalg.svd(np.delete(X, i, axis=0), full_matrices=False)[2][0]
            rows.append({'state_id': sid, 'position_cm': p, 'mass_g': m,
                         'cos_to_ray': float(abs(X[i] @ v) / np.linalg.norm(X[i]))})
    c = pd.DataFrame(rows)
    c.to_csv(T / 'assump_state_ray_cosine.csv', index=False)
    grp = pd.cut(c['mass_g'], [0, 1, 2.5, 5, 100], labels=['1 g', '2.5 g', '5 g', '10-50 g'])
    summ = c.groupby(grp, observed=True)['cos_to_ray'].agg(['count', 'median', 'min'])
    summ.to_csv(T / 'assump_state_ray_cosine_by_mass.csv')
    print(summ.round(3).to_string())


def reference_window_counts(df):
    A = task_a_frame(df)
    held = A[A['is_reference'] == 1].groupby('day').size()
    base = df[(df['is_reference'] == 1) & (df['part'] == 'first')].groupby('day').size()
    out = pd.DataFrame({'baseline_first_half': base, 'held_out_second_half': held})
    out.to_csv(T / 'reference_window_counts.csv')
    print(out.to_string())


# ----------------------------------------------------------------------------------------------- 2
def _window_cv(B, spec, model, splitter, groups=None):
    y = B['position_cm'].to_numpy()
    correct = np.zeros(len(B), bool)
    state_proba = []
    for tr, te in splitter.split(B, y, groups):
        a, b = B.iloc[tr], B.iloc[te]
        Xa, Xb = prepare(a, b, spec)
        m = make_model(model, DEFAULTS[model], SEED).fit(Xa, y[tr])
        pr = m.predict_proba(Xb)
        correct[te] = np.asarray(m.classes_)[pr.argmax(1)] == y[te]
        state_proba.append(pd.DataFrame(pr, columns=m.classes_).assign(state_id=b['state_id'].to_numpy()))
    return correct.mean()


def iid_leakage(B):
    rows = []
    for name in ['generic (proposal)', 'FDD relative']:
        spec = SPECS_B[name]
        for model in ('logistic', 'random_forest'):
            w_rand = _window_cv(B, spec, model, StratifiedKFold(5, shuffle=True, random_state=SEED))
            w_grp = _window_cv(B, spec, model, StratifiedGroupKFold(5, shuffle=True, random_state=SEED),
                               B['state_id'].to_numpy())
            p = run_cv(B, 'position_cm', spec, model, nested=False, n_jobs=8)
            w_loso = float(np.average(p['window_acc'], weights=p['n_windows']))
            rows.append({'features': name, 'model': model, 'window_acc_random_5fold': w_rand,
                         'window_acc_grouped_5fold': w_grp, 'window_acc_loso': w_loso, 'state_acc_loso': acc_fn(p)})
            print('[iid]', rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(T / 'assump_iid_leakage.csv', index=False)


# ----------------------------------------------------------------------------------------------- 3a
def within_state_normality(df, B):
    fams = {
        'FDD frequency shifts (modes 2-6)': [f'fdd_rel_df{k}' for k in range(2, 7)],
        'FDD damping changes': [f'fdd_rel_dzeta{k}' for k in range(2, 7)],
        'FDD MAC values': [f'fdd_rel_mac{k}' for k in range(2, 7)],
        'FDD mode-shape changes': [c for c in fdd_rel_cols(B.columns) if '_dphi' in c],
        'time-domain + cross-sensor (proposal)': time_cols(B.columns) + cross_cols(B.columns),
        'spectral (proposal)': spectral_cols(B.columns),
    }
    rows = []
    for fam, cols in fams.items():
        ps = []
        for sid, g in B.groupby('state_id'):
            for c in cols:
                x = g[c].dropna().to_numpy(float)
                if len(x) >= 8 and np.ptp(x) > 0:
                    ps.append(shapiro(x).pvalue)
        ps = np.array(ps)
        rows.append({'family': fam, 'sample': '34 mass states', 'n_tests': len(ps),
                     'frac_p_below_0.05': float(np.mean(ps < 0.05)), 'frac_p_below_0.001': float(np.mean(ps < 0.001))})
    # the three reference recordings (absolute FDD frequencies, all accepted windows)
    ref = df[df['is_reference'] == 1]
    ps = [shapiro(g[f'fdd_f{k}'].dropna().to_numpy(float)).pvalue for _, g in ref.groupby('day') for k in range(2, 7)]
    ps = np.array(ps)
    rows.append({'family': 'FDD frequencies (modes 2-6)', 'sample': '3 reference recordings', 'n_tests': len(ps),
                 'frac_p_below_0.05': float(np.mean(ps < 0.05)), 'frac_p_below_0.001': float(np.mean(ps < 0.001))})
    out = pd.DataFrame(rows)
    out.to_csv(T / 'assump_within_state_normality.csv', index=False)
    print(out.round(3).to_string(index=False))


# ----------------------------------------------------------------------------------------------- 3b
def class_geometry(B):
    shift = [f'fdd_rel_df{k}' for k in range(1, 7)]
    S = B.groupby('state_id').agg({**{c: 'mean' for c in shift}, 'day': 'first', 'position_cm': 'first',
                                   'mass_g': 'first'})
    S.to_csv(T / 'state_mean_shifts.csv')
    win = [f'fdd_rel_df{k}' for k in range(2, 7)]            # window-level modes (mode 1 is per recording)
    rows, dirs = [], {}
    for p in POS:
        X = S[S['position_cm'] == p][shift].to_numpy(float)
        _, sv, vt = np.linalg.svd(X, full_matrices=False)            # uncentred: one ray through the origin?
        dirs[p] = vt[0] * np.sign(vt[0][np.argmax(np.abs(vt[0]))])
        Xc = X - X.mean(0)
        svc = np.linalg.svd(Xc, compute_uv=False)
        g = B[B['position_cm'] == p]
        W = g[win].to_numpy(float)
        tot = np.nansum((W - np.nanmean(W, 0)) ** 2)
        within = sum(np.nansum((gg[win].to_numpy(float) - np.nanmean(gg[win].to_numpy(float), 0)) ** 2)
                     for _, gg in g.groupby('state_id'))
        rows.append({'position_cm': p, 'n_states': len(X),
                     'ray_energy_frac': float(sv[0] ** 2 / np.sum(sv ** 2)),
                     'pc1_var_frac_centred': float(svc[0] ** 2 / np.sum(svc ** 2)),
                     'between_state_frac_of_class_scatter': float(1 - within / tot)})
    geo = pd.DataFrame(rows)
    cos = pd.DataFrame([[abs(float(dirs[a] @ dirs[b])) for b in POS] for a in POS], index=POS, columns=POS)
    geo = geo.join(cos.add_prefix('abs_cos_ray_').reset_index(drop=True))
    geo.to_csv(T / 'assump_class_geometry.csv', index=False)
    print(geo.round(3).to_string(index=False))


# ----------------------------------------------------------------------------------------------- 3c
def _design(S, days, kind, with_day=True):
    cols = []
    if with_day:
        cols += [(S['day'] == d).astype(float).to_numpy() for d in days]
    for p in POS:
        ind = (S['position_cm'] == p).astype(float).to_numpy()
        m = S['mass_g'].to_numpy(float)
        cols.append(ind * m)
        if kind == 'quadratic':
            cols.append(ind * m * m)
    return np.column_stack(cols)


def mass_curve_fit():
    S = pd.read_csv(T / 'state_mean_shifts.csv')
    days = sorted(S['day'].unique())
    rows = []
    for k in range(1, 7):
        y = S[f'fdd_rel_df{k}'].to_numpy(float)
        for kind, with_day in [('linear', True), ('quadratic', True), ('quadratic', False)]:
            X = _design(S, days, kind, with_day)
            pred = np.zeros_like(y)
            for i in range(len(S)):                     # leave-one-state-out prediction of the shift
                mask = np.arange(len(S)) != i
                coef, *_ = np.linalg.lstsq(X[mask], y[mask], rcond=None)
                pred[i] = X[i] @ coef
            coef_all, *_ = np.linalg.lstsq(X, y, rcond=None)
            res_in = y - X @ coef_all
            press = np.sum((y - pred) ** 2)
            rows.append({'mode': k, 'model': f'{kind} in mass' + (' + day offsets' if with_day else ''),
                         'n_params': X.shape[1], 'R2_in_sample': 1 - np.sum(res_in ** 2) / np.sum((y - y.mean()) ** 2),
                         'R2_loso': 1 - press / np.sum((y - y.mean()) ** 2),
                         'rmse_loso_pct': float(np.sqrt(press / len(y))), 'shift_range_pct': float(np.ptp(y))})
    out = pd.DataFrame(rows)
    out.to_csv(T / 'assump_mass_curve_fit.csv', index=False)
    print(out.round(4).to_string(index=False))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='all', help="'all' or 'extra' (raw shifts, ray cosines, window counts)")
    args = ap.parse_args()
    df = load_features(30)
    B = task_b_frame(df)
    if args.only == 'all':
        class_geometry(B)
        mass_curve_fit()
        within_state_normality(df, B)
        iid_leakage(B)
        gaussian_classifiers(B)
    state_ray_cosine()
    reference_window_counts(df)
    raw_shift_models(B)
    print('done')


if __name__ == '__main__':
    main()
