"""Detection sensitivity: how much of the detection can be attributed to the mass rather than to the session?

The held-out reference halves are compared with the first half of the *same* recording (a within-recording null),
whereas every mass state is a separate recording made at another time of the day. Part of a mass state's shift can
therefore be a session offset rather than the mass. Two checks:

1. Offset removed. One-class detectors on the same-day frequency shifts (modes 2-6). In every leave-one-state-out fold,
   the day offsets are estimated from the training mass states with the drift model and subtracted from the
   mass-state rows only (train and test); reference rows are unchanged. The run without the correction is reported
   alongside. Only frequency shifts are used: the drift model describes frequency shifts, and applied to mode-shape
   and damping features it subtracts lack-of-fit instead of a session offset, which makes every state trivially
   "detectable" (checked; not reported).
2. Attributable limit. A state's shift is credited to the mass if, in at least one mode, it is at least twice the
   largest day offset of that mode (modes 1-4 and 6; mode 5 is too noisy).
"""
from pathlib import Path
import sys, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings('ignore')
from src.datasets import load_features, task_a_frame, task_b_frame
from src.drift import DriftCorrector
from src.evaluation import bootstrap_ci
from src.features import fdd_rel_cols
from src.models import NOVELTY_MODELS, NoveltyPipeline

T = Path('results/tables')


def _fold(A, cols, sid, model, correct, seed=5730):
    test, train = A[A['state_id'] == sid], A[A['state_id'] != sid]
    if correct:
        dc = DriftCorrector(cols).fit(train)                # uses the training mass states only

        def corr(df):
            out = df.copy()
            m = (out['is_reference'] == 0).to_numpy()
            if m.any():
                out.loc[m, cols] = dc.transform(out[m])[cols].to_numpy()
            return out
        train, test = corr(train), corr(test)
    refs = train[train['is_reference'] == 1]
    oos = []
    for r in refs['state_id'].unique():
        a, b = refs[refs['state_id'] != r], refs[refs['state_id'] == r]
        oos.append(NoveltyPipeline(model, seed).fit(a[cols].to_numpy(float)).score(b[cols].to_numpy(float)))
    thr = float(np.percentile(np.concatenate(oos), 95))
    s = NoveltyPipeline(model, seed).fit(refs[cols].to_numpy(float)).score(test[cols].to_numpy(float))
    return {'state_id': sid, 'model': model, 'offset_removed': correct, 'score': float(np.median(s)),
            'detected': int(np.mean(s > thr) > 0.5)}


def main():
    A = task_a_frame(load_features(30))
    cols = [c for c in fdd_rel_cols(list(A.columns)) if '_rel_df' in c]      # frequency shifts, modes 2-6
    jobs = [(m, sid, c) for c in (False, True) for m in NOVELTY_MODELS for sid in A['state_id'].unique()]
    p = pd.DataFrame(Parallel(n_jobs=8)(delayed(_fold)(A, cols, sid, m, c) for m, sid, c in jobs))
    truth = A.drop_duplicates('state_id').set_index('state_id')
    for c in ('is_reference', 'mass_g', 'position_cm'):
        p[c] = p['state_id'].map(truth[c])
    p['true'] = 1 - p['is_reference']
    rows = []
    for (c, m), g in p.groupby(['offset_removed', 'model']):
        rows.append({'offset_removed': c, 'model': m, 'auc': roc_auc_score(g['true'], g['score']),
                     'auc_ci': '[%.2f, %.2f]' % bootstrap_ci(g, lambda b: roc_auc_score(b['true'], b['score'])),
                     'balanced_accuracy': balanced_accuracy_score(g['true'], g['detected']),
                     'detected_states': f"{int(g.loc[g.true == 1, 'detected'].sum())}/{int((g.true == 1).sum())}",
                     'false_alarms_ref': f"{int(g.loc[g.true == 0, 'detected'].sum())}/{int((g.true == 0).sum())}"})
    out = pd.DataFrame(rows)
    ch = p[p['is_reference'] == 0]
    bym = ch.pivot_table(index=['offset_removed', 'model'], columns='mass_g', values='detected', aggfunc='mean')
    small = ch[ch['mass_g'] <= 5].pivot_table(index='state_id', columns=['offset_removed', 'model'], values='detected')
    out.to_csv(T / 'taskA_offset_removed_metrics.csv', index=False)
    bym.to_csv(T / 'taskA_offset_removed_by_mass.csv')
    p.to_csv(T / 'taskA_offset_removed_predictions.csv', index=False)
    print(out.round(3).to_string(index=False)); print(bym.round(2).to_string()); print(small.to_string())


def attributable_limit():
    """Conservative detectability: a state's shift is credited to the mass only if, in at least one mode, it exceeds
    twice the largest day offset of that mode (offsets between the reference recording and the other recordings of a
    day, estimated with the drift model on all mass states). Modes 1-4 and 6 (mode 5 is too noisy)."""
    B = task_b_frame(load_features(30))
    allc = [f'fdd_rel_df{k}' for k in range(1, 7)]
    cols = [f'fdd_rel_df{k}' for k in (1, 2, 3, 4, 6)]
    dc = DriftCorrector(allc).fit(B)
    offmax = dc.offsets_[cols].abs().max()
    sm = B.groupby('state_id').agg({**{c: 'mean' for c in cols}, 'position_cm': 'first', 'mass_g': 'first'})
    sm['ratio_to_session_offset'] = (sm[cols].abs() / offmax).max(axis=1)
    sm['attributable'] = sm['ratio_to_session_offset'] >= 2.0
    tab = sm.pivot_table(index='position_cm', columns='mass_g', values='ratio_to_session_offset')
    tab.to_csv(T / 'taskA_shift_to_session_offset_ratio.csv')
    dc.offsets_.to_csv(T / 'session_offsets_same_day_reference.csv')
    print('largest session offset per mode (%):', offmax.round(3).to_dict())
    print(tab.round(1).to_string())


if __name__ == '__main__':
    main()
    attributable_limit()
