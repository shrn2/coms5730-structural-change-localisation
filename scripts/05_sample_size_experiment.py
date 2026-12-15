"""Sample-size experiments for localisation (leave-one-state-out, state-level accuracy).

(a) Number of training *states*: for each held-out state, train on a random subset of k of the other 33
    states (at least one per position), repeated R times.
(b) Number of *windows* per training state: all states are used but each contributes only w windows.
    Windows from one recording are strongly correlated, so (b) is expected to saturate early.
"""
from pathlib import Path
import argparse, sys, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings('ignore')
from src.cv import prepare
from src.datasets import SPECS_B, load_features, task_b_frame
from src.features import fdd_shift_cols
from src.models import make_model
from src.physics import PhysCurveClassifier

T, F = Path('results/tables'), Path('results/figures')
CONFIGS = [('generic (proposal)', 'logistic'), ('generic (proposal)', 'random_forest'),
           ('FDD relative + drift', 'logistic'), ('FDD relative + drift', 'random_forest')]


def _predict_state(train, test, spec_name, model):
    Xtr, Xte = prepare(train, test, SPECS_B[spec_name])
    m = make_model(model).fit(Xtr, train['position_cm'])
    proba = m.predict_proba(Xte).mean(axis=0)
    return m.classes_[int(np.argmax(proba))]


def _physcurve_state(train, test, shift):
    tr = train.groupby('state_id').agg({**{c: 'mean' for c in shift}, 'day': 'first', 'position_cm': 'first', 'mass_g': 'first'})
    te = test.groupby('state_id').agg({**{c: 'mean' for c in shift}, 'day': 'first'})
    m = PhysCurveClassifier(drift=False).fit(tr[shift].to_numpy(), tr['day'].tolist(), tr['position_cm'].tolist(), tr['mass_g'].tolist())
    return m.predict(te[shift].to_numpy(), te['day'].tolist())[0][0]


def _states_run(B, k, rep, seed):
    rng = np.random.default_rng(seed + 1000 * k + rep)
    st = B.drop_duplicates('state_id')[['state_id', 'position_cm']]
    shift = fdd_shift_cols(B.columns)
    out = []
    for _, r in st.iterrows():
        others = st[st['state_id'] != r['state_id']]
        first = others.groupby('position_cm')['state_id'].apply(lambda s: rng.choice(s.to_numpy())).tolist()
        rest = others[~others['state_id'].isin(first)]['state_id'].to_numpy()
        chosen = first + list(rng.choice(rest, size=max(0, k - len(first)), replace=False))
        train, test = B[B['state_id'].isin(chosen)], B[B['state_id'] == r['state_id']]
        for spec_name, model in CONFIGS:
            out.append({'k_states': k, 'repeat': rep, 'features': spec_name, 'model': model,
                        'correct': int(_predict_state(train, test, spec_name, model) == r['position_cm'])})
        out.append({'k_states': k, 'repeat': rep, 'features': 'shifts', 'model': 'physics curve',
                    'correct': int(_physcurve_state(train, test, shift) == r['position_cm'])})
    return out


def _windows_run(B, w, rep, seed):
    rng = np.random.default_rng(seed + 7 * w + rep)
    sub = B.groupby('state_id', group_keys=False).apply(
        lambda g: g.iloc[np.sort(rng.choice(len(g), size=min(w, len(g)), replace=False))])
    out = []
    for sid in B['state_id'].unique():
        train, test = sub[sub['state_id'] != sid], B[B['state_id'] == sid]
        truth = test['position_cm'].iloc[0]
        for spec_name, model in CONFIGS:
            out.append({'windows_per_state': w, 'repeat': rep, 'features': spec_name, 'model': model,
                        'correct': int(_predict_state(train, test, spec_name, model) == truth)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repeats', type=int, default=20)
    ap.add_argument('--n-jobs', type=int, default=8)
    ap.add_argument('--seed', type=int, default=5730)
    args = ap.parse_args()
    T.mkdir(parents=True, exist_ok=True); F.mkdir(parents=True, exist_ok=True)
    B = task_b_frame(load_features(30))
    ks = [5, 10, 15, 20, 25, 30, 33]
    jobs = [(k, r) for k in ks for r in range(args.repeats if k < 33 else 1)]
    res = Parallel(n_jobs=args.n_jobs)(delayed(_states_run)(B, k, r, args.seed) for k, r in jobs)
    a = pd.DataFrame([x for xs in res for x in xs])
    curve_a = a.groupby(['features', 'model', 'k_states', 'repeat'])['correct'].mean().groupby(
        ['features', 'model', 'k_states']).agg(['mean', 'std']).reset_index()
    curve_a.to_csv(T / 'sample_size_states.csv', index=False)
    ws = [1, 2, 4, 8, 1000]
    jobs = [(w, r) for w in ws for r in range(10 if w < 1000 else 1)]
    res = Parallel(n_jobs=args.n_jobs)(delayed(_windows_run)(B, w, r, args.seed) for w, r in jobs)
    b = pd.DataFrame([x for xs in res for x in xs])
    curve_b = b.groupby(['features', 'model', 'windows_per_state', 'repeat'])['correct'].mean().groupby(
        ['features', 'model', 'windows_per_state']).agg(['mean', 'std']).reset_index()
    curve_b['windows_per_state'] = curve_b['windows_per_state'].replace(1000, 'all')
    curve_b.to_csv(T / 'sample_size_windows.csv', index=False)
    print(curve_a.round(3).to_string(index=False)); print(curve_b.round(3).to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for (f_, m_), g in curve_a.groupby(['features', 'model']):
        axes[0].errorbar(g['k_states'], g['mean'], yerr=g['std'].fillna(0), marker='o', capsize=2, label=f'{f_}, {m_}')
    axes[0].set_xlabel('Training structural states'); axes[0].set_ylabel('State-level accuracy (LOSO)')
    axes[0].set_ylim(0, 1.05); axes[0].axhline(0.2, color='grey', ls=':', lw=1); axes[0].legend(fontsize=7)
    axes[0].set_title('(a) more structural states')
    for (f_, m_), g in curve_b.groupby(['features', 'model']):
        x = np.arange(len(g))
        axes[1].errorbar(x, g['mean'], yerr=g['std'].fillna(0), marker='o', capsize=2, label=f'{f_}, {m_}')
        axes[1].set_xticks(x); axes[1].set_xticklabels(g['windows_per_state'].astype(str))
    axes[1].set_xlabel('Windows per training state (all 33 training states used)'); axes[1].set_ylim(0, 1.05)
    axes[1].axhline(0.2, color='grey', ls=':', lw=1); axes[1].legend(fontsize=7); axes[1].set_title('(b) more windows per state')
    fig.tight_layout(); fig.savefig(F / 'sample_size_curves.png', dpi=200); plt.close(fig)


if __name__ == '__main__':
    main()
