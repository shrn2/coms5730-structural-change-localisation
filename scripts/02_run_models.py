"""Main experiments (window length 30 s).

Task B, localisation (34 mass states, 5 classes), leave-one-state-out (LOSO), nested CV for the ML models:
  * proposal features vs FDD features, with/without in-fold drift correction
  * logistic regression, random forest, gradient boosting
  * physics-informed curve classifier, FE model-based baseline (authors' method), day-only baseline
  * the same physics models on the shifts exactly as published in LiveBeamModalData.mat
  * bootstrap CIs over states, McNemar tests, label-permutation tests (within day and global)
  * shortcut audit: how well each feature family predicts the measurement day
Task A, detection (34 mass states + 3 held-out reference halves), LOSO:
  * supervised classifiers and one-class detectors, detection rate per mass, cross-day negative control
"""
from pathlib import Path
import argparse, json, sys, time, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings('ignore')
from src.cv import (FeatureSpec, day_only_baseline, permutation_test, permute_positions, run_cv, run_detection_cv,
                    run_fe_cv, run_physcurve_cv)
from src.data_io import read_metadata
from src.datasets import SPECS_A, SPECS_B, fe_table, load_features, published_frame, task_a_frame, task_b_frame
from src.drift import DriftCorrector
from src.evaluation import (POSITIONS, acc_fn, bootstrap_ci, detection_metrics, f1_fn, localisation_metrics,
                            mcnemar_exact, per_mass_accuracy, save_confusion, save_rf_importance)
from src.features import fdd_rel_cols, fdd_shift_cols, generic_cols
from src.models import ML_MODELS, NOVELTY_MODELS, make_model
from src.physics import PhysCurveClassifier
from sklearn.metrics import roc_auc_score

T, F = Path('results/tables'), Path('results/figures')


def summarise_b(pred):
    m = localisation_metrics(pred)
    m['acc_ci'] = '[%.2f, %.2f]' % bootstrap_ci(pred, acc_fn)
    m['f1_ci'] = '[%.2f, %.2f]' % bootstrap_ci(pred, f1_fn)
    m['window_acc'] = pred['window_acc'].mean() if 'window_acc' in pred else np.nan
    m['model'], m['features'] = pred['model'].iloc[0], pred['features'].iloc[0]
    return m


def physcurve_perm(B, cols, n_perm, within_day, seed=5730):
    rng = np.random.default_rng(seed)
    obs = run_physcurve_cv(B, cols, drift=False)
    obs_acc = acc_fn(obs)
    null = [acc_fn(run_physcurve_cv(permute_positions(B, rng, within_day), cols, drift=False)) for _ in range(n_perm)]
    null = np.array(null)
    return {'observed_acc': obs_acc, 'null_mean': null.mean(), 'null_95': np.percentile(null, 95),
            'p_value': (1 + np.sum(null >= obs_acc)) / (1 + n_perm)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-perm', type=int, default=200)
    ap.add_argument('--n-jobs', type=int, default=8)
    args = ap.parse_args()
    T.mkdir(parents=True, exist_ok=True); F.mkdir(parents=True, exist_ok=True)
    df = load_features(30)
    B = task_b_frame(df)
    shift = fdd_shift_cols(B.columns)
    preds, rows = [], []

    # ------------------------------------------------------------------ Task B: ML models (nested LOSO)
    for name, spec in SPECS_B.items():
        for model in ML_MODELS:
            t0 = time.time()
            p = run_cv(B, 'position_cm', spec, model, nested=True, n_jobs=args.n_jobs)
            preds.append(p); rows.append(summarise_b(p))
            print(f'[B] {name:32s} {model:18s} acc={rows[-1]["accuracy"]:.3f} {rows[-1]["acc_ci"]} '
                  f'F1={rows[-1]["f1_macro"]:.3f} ({time.time() - t0:.0f}s)', flush=True)

    # ------------------------------------------------------------------ physics models and baselines
    table, pos, mass = fe_table()
    phys = [run_physcurve_cv(B, shift, drift=False), run_physcurve_cv(B, shift, drift=True)]
    for modes in ((2, 3, 4), (1, 2, 3, 4)):
        for d in (False, True):
            phys.append(run_fe_cv(B, shift, table, pos, mass, modes=modes, drift=d))
    phys.append(day_only_baseline(B))
    meta = read_metadata('data/metadata.csv')
    P = published_frame(meta)
    pub_cols = [f'pub_rel_df{k}' for k in range(1, 7)]
    for d in (False, True):
        p = run_physcurve_cv(P, ['pub_rel_df2', 'pub_rel_df3', 'pub_rel_df4'], drift=d)
        p['features'] = 'published shifts (modes 2-4)'; phys.append(p)
        p = run_fe_cv(P, pub_cols, table, pos, mass, modes=(2, 3, 4), drift=d)
        p['features'] = 'published shifts (modes 2-4)'; phys.append(p)
    for p in phys:
        preds.append(p); rows.append(summarise_b(p))
        print(f'[B] {p["features"].iloc[0]:32s} {p["model"].iloc[0]:28s} acc={rows[-1]["accuracy"]:.3f} '
              f'{rows[-1]["acc_ci"]} MAE={rows[-1]["mean_abs_error_cm"]:.1f} cm', flush=True)

    metrics = pd.DataFrame(rows)
    cols = ['features', 'model', 'accuracy', 'acc_ci', 'f1_macro', 'f1_ci', 'mean_abs_error_cm', 'within_20cm',
            'window_acc', 'n_states']
    metrics[cols].to_csv(T / 'taskB_loso_metrics.csv', index=False)
    allp = pd.concat(preds, ignore_index=True)
    allp.to_csv(T / 'taskB_loso_predictions.csv', index=False)
    pm = allp.assign(correct=(allp['pred'].astype(float) == allp['true'].astype(float))) \
             .pivot_table(index=['features', 'model'], columns='mass_g', values='correct', aggfunc='mean')
    pm.to_csv(T / 'taskB_per_mass_accuracy.csv')

    # ------------------------------------------------------------------ McNemar comparisons
    def key(f, m):
        return allp[(allp['features'] == f) & (allp['model'] == m)].set_index('state_id').sort_index()
    ml = metrics[metrics['model'].isin(ML_MODELS)]
    best_generic = ml[ml['features'] == 'generic (proposal)'].sort_values('accuracy').iloc[-1]
    best_fdd = ml[ml['features'].str.startswith('FDD')].sort_values('accuracy').iloc[-1]
    pairs = [(('generic (proposal)', best_generic['model']), (best_fdd['features'], best_fdd['model'])),
             (('FDD relative', 'logistic'), ('FDD relative + drift', 'logistic')),
             (('FDD relative', 'random_forest'), ('FDD relative + drift', 'random_forest')),
             (('FDD absolute', best_fdd['model']), ('FDD relative', best_fdd['model'])),
             ((best_fdd['features'], best_fdd['model']), ('shifts', 'physics curve')),
             (('shifts', 'FE model (modes 234)'), ('shifts', 'physics curve')),
             (('generic (proposal)', best_generic['model']), ('shifts', 'physics curve'))]
    mc = []
    for a, b in pairs:
        A_, B_ = key(*a), key(*b)
        r = mcnemar_exact((A_['pred'] == A_['true']).to_numpy(), (B_['pred'] == B_['true']).to_numpy())
        mc.append({'A': ' | '.join(a), 'B': ' | '.join(b), 'acc_A': acc_fn(A_), 'acc_B': acc_fn(B_), **r})
    pd.DataFrame(mc).to_csv(T / 'taskB_mcnemar.csv', index=False)
    print(pd.DataFrame(mc).round(3).to_string(index=False))

    # ------------------------------------------------------------------ permutation tests
    perm = []
    for spec_name, model in [('generic (proposal)', 'random_forest'), ('FDD relative + drift', 'logistic')]:
        for within in (True, False):
            n_perm = args.n_perm if model == 'logistic' else min(args.n_perm, 100)
            r = permutation_test(B, SPECS_B[spec_name], model, n_perm=n_perm, within_day=within, n_jobs=args.n_jobs)
            perm.append({'features': spec_name, 'model': model, 'permutation': 'within day' if within else 'global', 'n_perm': n_perm,
                         **{k: v for k, v in r.items() if k != 'null'}})
            print('[perm]', perm[-1], flush=True)
    for within in (True, False):
        r = physcurve_perm(B, shift, args.n_perm, within)
        perm.append({'features': 'shifts', 'model': 'physics curve', 'permutation': 'within day' if within else 'global', 'n_perm': args.n_perm, **r})
        print('[perm]', perm[-1], flush=True)
    pd.DataFrame(perm).to_csv(T / 'taskB_permutation_tests.csv', index=False)

    # ------------------------------------------------------------------ shortcut audit: predict the day
    dayp = []
    # (drift-corrected features are excluded: the correction uses the day of the test state by design)
    for name in ['time (proposal)', 'spectral (proposal)', 'generic (proposal)', 'FDD absolute', 'FDD relative']:
        for model in ('logistic', 'random_forest'):
            p = run_cv(B, 'day', SPECS_B[name], model, nested=False, n_jobs=args.n_jobs)
            dayp.append({'features': name, 'model': model, 'day_accuracy': acc_fn(p)})
    pd.DataFrame(dayp).to_csv(T / 'day_predictability.csv', index=False)
    print(pd.DataFrame(dayp).round(3).to_string(index=False))

    # ------------------------------------------------------------------ figures for task B
    for f_, m_, tag in [('generic (proposal)', best_generic['model'], 'generic'),
                        (best_fdd['features'], best_fdd['model'], 'fdd_best'),
                        ('shifts', 'physics curve', 'physcurve'), ('shifts', 'FE model (modes 234)', 'fe234')]:
        k = key(f_, m_)
        save_confusion(k['true'].astype(int), k['pred'].astype(int), f'{f_} | {m_}\nLOSO, 34 states',
                       F / f'taskB_confusion_{tag}.png', labels=POSITIONS)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for (f_, m_), lab in [(('generic (proposal)', best_generic['model']), f'proposal features, {best_generic["model"]}'),
                          ((best_fdd['features'], best_fdd['model']), f'{best_fdd["features"]}, {best_fdd["model"]}'),
                          (('shifts', 'physics curve'), 'physics-informed curve classifier'),
                          (('shifts', 'FE model (modes 234)'), 'FE model-based (authors)')]:
        s = per_mass_accuracy(key(f_, m_))
        ax.plot(s.index, s.values, marker='o', label=lab)
    ax.set_xscale('log'); ax.set_xticks([1, 2.5, 5, 10, 15, 20, 25, 50]); ax.set_xticklabels(['1', '2.5', '5', '10', '15', '20', '25', '50'])
    ax.set_xlabel('Added mass (g)'); ax.set_ylabel('State-level accuracy (LOSO)'); ax.set_ylim(-0.05, 1.05)
    ax.axhline(0.2, color='grey', ls=':', lw=1); ax.legend(fontsize=8); ax.set_title('Localisation accuracy by added mass')
    fig.tight_layout(); fig.savefig(F / 'taskB_accuracy_by_mass.png', dpi=200); plt.close(fig)
    # random-forest importances (fit on all states, interpretation only)
    for spec_name, tag in [('FDD relative + drift', 'fdd'), ('generic (proposal)', 'generic')]:
        spec = SPECS_B[spec_name]
        if spec.drift_cols is not None:
            Xall = DriftCorrector(spec.drift_cols(list(B.columns))).fit(B).transform(B)
        else:
            Xall = B
        cols_ = spec.cols(list(Xall.columns))
        rf = make_model('random_forest', {'max_depth': None}).fit(Xall[cols_], B['position_cm'])
        save_rf_importance(rf, cols_, T / f'taskB_rf_importance_{tag}.csv', F / f'taskB_rf_importance_{tag}.png', top_n=20)

    # ------------------------------------------------------------------ Task A: detection
    A = task_a_frame(df)
    A_cross = task_a_frame(df, day_map={1: 2, 2: 3, 3: 1})
    extra = {s: g for s, g in A_cross[A_cross['is_reference'] == 1].groupby('state_id')}
    det_rows, det_preds = [], []
    for name, spec in SPECS_A.items():
        for model in ML_MODELS + NOVELTY_MODELS:
            p = run_detection_cv(A, spec, model, novelty=model in NOVELTY_MODELS, n_jobs=args.n_jobs,
                                 extra_test=extra if name == 'FDD relative' else None)
            m = detection_metrics(p)
            main_ = p[p['test'] == 'main']
            m['auc_ci'] = '[%.2f, %.2f]' % bootstrap_ci(main_, lambda b: roc_auc_score(b['true'], b['score']))
            m.update({'features': name, 'model': model})
            det_rows.append(m); det_preds.append(p)
            print(f'[A] {name:20s} {model:18s} ' + ' '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in m.items() if k not in ('features', 'model')), flush=True)
    det = pd.DataFrame(det_rows)
    det[['features', 'model', 'auc', 'auc_ci', 'balanced_accuracy', 'detection_rate', 'false_alarms_ref',
         'false_alarms_cross_day_ref']].to_csv(T / 'taskA_loso_metrics.csv', index=False)
    dp = pd.concat(det_preds, ignore_index=True)
    dp.to_csv(T / 'taskA_predictions.csv', index=False)
    bym = dp[(dp['test'] == 'main') & (dp['is_reference'] == 0)].pivot_table(
        index=['features', 'model'], columns='mass_g', values='detected', aggfunc='mean')
    bym.to_csv(T / 'taskA_detection_by_mass.csv')
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for (f_, m_) in [('generic (proposal)', 'random_forest'), ('FDD relative', 'logistic'),
                     ('FDD relative', 'mahalanobis'), ('FDD relative', 'one_class_svm')]:
        s = bym.loc[(f_, m_)]
        ax.plot(s.index, s.values, marker='o', label=f'{f_}, {m_}')
    ax.set_xscale('log'); ax.set_xticks([1, 2.5, 5, 10, 15, 20, 25, 50]); ax.set_xticklabels(['1', '2.5', '5', '10', '15', '20', '25', '50'])
    ax.set_xlabel('Added mass (g)'); ax.set_ylabel('Detection rate (LOSO)'); ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8); ax.set_title('Detection rate by added mass')
    fig.tight_layout(); fig.savefig(F / 'taskA_detection_by_mass.png', dpi=200); plt.close(fig)
    print('done')


if __name__ == '__main__':
    main()
