"""Grouped cross-validation at the structural-state level.

* Every window of a recording (structural state) is always in the same partition.
* Window predictions are averaged into one prediction per state; all headline metrics are per state.
* Drift correction and derived features are fitted inside every outer fold, every inner (tuning)
  fold and every permutation, using only the training states of that fold.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from .drift import DriftCorrector
from .features import fdd_shift_cols
from .models import DEFAULTS, GRIDS, NoveltyPipeline, make_model
from .physics import FELocaliser, PhysCurveClassifier
from .reference import add_direction


@dataclass
class FeatureSpec:
    name: str
    cols: Callable[[list], list]
    drift_cols: Callable[[list], list] | None = None
    direction: bool = False


def prepare(train: pd.DataFrame, test: pd.DataFrame, spec: FeatureSpec):
    if spec.drift_cols is not None:
        dc = DriftCorrector(spec.drift_cols(list(train.columns))).fit(train)
        train, test = dc.transform(train), dc.transform(test)
    if spec.direction:
        sc = fdd_shift_cols(list(train.columns))
        train, test = add_direction(train, sc), add_direction(test, sc)
    cols = spec.cols(list(train.columns))
    return train[cols], test[cols]


def make_folds(df: pd.DataFrame, protocol: str):
    states = df.drop_duplicates('state_id')
    if protocol == 'loso':
        return [[s] for s in states['state_id']]
    if protocol == 'lomo':
        return [states.loc[states['mass_g'] == m, 'state_id'].tolist() for m in sorted(states['mass_g'].unique())]
    raise ValueError(protocol)


def _state_truth(df):
    return df.drop_duplicates('state_id').set_index('state_id')[['day', 'position_cm', 'mass_g', 'is_reference']]


# --------------------------------------------------------------------------- classifiers (window level)
def _fit_proba(model_name, params, Xtr, ytr, Xte, seed):
    m = make_model(model_name, params, seed)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte), list(m.classes_)


def _select_params(train, y_col, spec, model_name, seed, n_inner=4):
    grid = GRIDS[model_name]
    y, g = train[y_col].to_numpy(), train['state_id'].to_numpy()
    cv = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    scores = np.zeros(len(grid))
    for tr_idx, va_idx in cv.split(train, y, g):
        a, b = train.iloc[tr_idx], train.iloc[va_idx]
        Xa, Xb = prepare(a, b, spec)
        for i, params in enumerate(grid):
            proba, classes = _fit_proba(model_name, params, Xa, a[y_col], Xb, seed)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                scores[i] += balanced_accuracy_score(b[y_col], np.asarray(classes)[proba.argmax(1)])
    return grid[int(np.argmax(scores))]


def _outer_fold(df, test_ids, y_col, spec, model_name, nested, seed, params=None):
    test, train = df[df['state_id'].isin(test_ids)], df[~df['state_id'].isin(test_ids)]
    if params is None:
        params = _select_params(train, y_col, spec, model_name, seed) if nested else DEFAULTS[model_name]
    Xtr, Xte = prepare(train, test, spec)
    proba, classes = _fit_proba(model_name, params, Xtr, train[y_col], Xte, seed)
    out = pd.DataFrame(proba, columns=[f'p_{c}' for c in classes])
    out['state_id'] = test['state_id'].to_numpy()
    agg = out.groupby('state_id').mean()
    agg['pred'] = [classes[i] for i in agg.to_numpy().argmax(axis=1)]
    win_pred = np.asarray(classes)[proba.argmax(1)]
    win_true = test[y_col].to_numpy()
    agg['window_acc'] = pd.Series(win_pred == win_true).groupby(out['state_id'].to_numpy()).mean()
    agg['n_windows'] = out.groupby('state_id').size()
    agg['params'] = str(params)
    return agg.reset_index()


def run_cv(df, y_col, spec, model_name, protocol='loso', nested=True, seed=5730, n_jobs=8, params=None):
    folds = make_folds(df, protocol)
    res = Parallel(n_jobs=n_jobs)(delayed(_outer_fold)(df, ids, y_col, spec, model_name, nested, seed, params)
                                  for ids in folds)
    pred = pd.concat(res, ignore_index=True)
    truth = _state_truth(df)
    pred['true'] = pred['state_id'].map(df.drop_duplicates('state_id').set_index('state_id')[y_col])
    for c in ('day', 'position_cm', 'mass_g', 'is_reference'):
        pred[c] = pred['state_id'].map(truth[c])
    pred['model'], pred['features'], pred['protocol'] = model_name, spec.name, protocol
    return pred


# --------------------------------------------------------------------------- state-level physics models
def _state_means(df, cols):
    agg = {c: 'mean' for c in cols}
    agg.update({'day': 'first', 'position_cm': 'first', 'mass_g': 'first'})
    return df.groupby('state_id').agg(agg)


def run_physcurve_cv(df, shift_cols, drift=True, protocol='loso'):
    S = _state_means(df, shift_cols)
    rows = []
    for ids in make_folds(df, protocol):
        tr, te = S.drop(index=ids), S.loc[ids]
        m = PhysCurveClassifier(drift=drift).fit(tr[shift_cols].to_numpy(), tr['day'].tolist(),
                                                tr['position_cm'].tolist(), tr['mass_g'].tolist())
        p, mass = m.predict(te[shift_cols].to_numpy(), te['day'].tolist())
        rows += [{'state_id': s, 'pred': pp, 'mass_hat': mm} for s, pp, mm in zip(ids, p, mass)]
    pred = pd.DataFrame(rows)
    return _finish_state_pred(pred, df, f"physics curve{' + drift' if drift else ''}", 'shifts', protocol)


def run_fe_cv(df, shift_cols_1to6, table, positions, masses, modes=(2, 3, 4), drift=False, weighted=False,
              protocol='loso', label=None):
    """Model-based baseline. Only the optional drift offsets / noise weights are estimated from the
    training states of each fold; the FE model itself is never fitted to the measurements."""
    S = _state_means(df, shift_cols_1to6)
    loc = FELocaliser(table, positions, masses, modes=modes)
    rows = []
    for ids in make_folds(df, protocol):
        te = S.loc[ids]
        X = te[shift_cols_1to6].to_numpy(float)
        w = None
        if drift or weighted:
            train = df[~df['state_id'].isin(ids)]
            dc = DriftCorrector(shift_cols_1to6).fit(train)
            if drift:
                X = X - dc.offsets_.reindex(te['day']).fillna(0.0).to_numpy()
            if weighted:
                w = 1.0 / np.maximum(dc.resid_sd_.to_numpy(), 1e-3) ** 2
        cls, pos, mass = loc.predict(X, w)
        rows += [{'state_id': s, 'pred': c, 'pos_hat_cm': p, 'mass_hat': m} for s, c, p, m in zip(ids, cls, pos, mass)]
    name = label or f"FE model (modes {''.join(map(str, modes))}){' + drift' if drift else ''}"
    return _finish_state_pred(pd.DataFrame(rows), df, name, 'shifts', protocol)


def _finish_state_pred(pred, df, model, features, protocol):
    truth = _state_truth(df)
    pred['true'] = pred['state_id'].map(truth['position_cm'])
    for c in ('day', 'position_cm', 'mass_g', 'is_reference'):
        pred[c] = pred['state_id'].map(truth[c])
    pred['model'], pred['features'], pred['protocol'] = model, features, protocol
    return pred


def day_only_baseline(df):
    """LOSO: predict the most frequent position among the training states measured on the same day."""
    st = _state_truth(df).reset_index()
    rows = []
    for _, r in st.iterrows():
        tr = st[(st['state_id'] != r['state_id']) & (st['day'] == r['day'])]
        counts = tr['position_cm'].value_counts()
        pred = min(counts[counts == counts.max()].index) if len(counts) else st['position_cm'].mode()[0]
        rows.append({'state_id': r['state_id'], 'pred': pred})
    return _finish_state_pred(pd.DataFrame(rows), df, 'day-only baseline', 'measurement day', 'loso')


# --------------------------------------------------------------------------- permutation test
def permute_positions(df, rng, within_day=True):
    st = df.drop_duplicates('state_id')[['state_id', 'day', 'position_cm']].copy()
    if within_day:
        st['perm'] = st.groupby('day')['position_cm'].transform(lambda s: rng.permutation(s.to_numpy()))
    else:
        st['perm'] = rng.permutation(st['position_cm'].to_numpy())
    out = df.copy()
    out['position_cm'] = out['state_id'].map(st.set_index('state_id')['perm'])
    return out


def permutation_test(df, spec, model_name, n_perm=100, within_day=True, seed=5730, n_jobs=8):
    obs = run_cv(df, 'position_cm', spec, model_name, nested=False, n_jobs=n_jobs)
    obs_acc = float((obs['pred'] == obs['true']).mean())
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        dp = permute_positions(df, rng, within_day)
        pr = run_cv(dp, 'position_cm', spec, model_name, nested=False, n_jobs=n_jobs)
        null.append(float((pr['pred'] == pr['true']).mean()))
    null = np.array(null)
    return {'observed_acc': obs_acc, 'null_mean': null.mean(), 'null_95': np.percentile(null, 95),
            'p_value': (1 + np.sum(null >= obs_acc)) / (1 + n_perm), 'null': null}


# --------------------------------------------------------------------------- detection (task A)
def _detect_fold(df, sid, spec, model_name, novelty, seed, extra_test=None):
    test, train = df[df['state_id'] == sid], df[df['state_id'] != sid]
    tests = {'main': test}
    if extra_test is not None and sid in extra_test:
        tests['cross_day'] = extra_test[sid]
    rows = []
    if novelty:
        refs = train[train['is_reference'] == 1]
        oos = []
        for r in refs['state_id'].unique():          # out-of-sample reference scores -> threshold
            a, b = refs[refs['state_id'] != r], refs[refs['state_id'] == r]
            Xa, Xb = prepare(a, b, spec)
            oos.append(NoveltyPipeline(model_name, seed).fit(Xa.to_numpy(float)).score(Xb.to_numpy(float)))
        thr = float(np.percentile(np.concatenate(oos), 95))
        for kind, te in tests.items():
            Xr, Xt = prepare(refs, te, spec)
            s = NoveltyPipeline(model_name, seed).fit(Xr.to_numpy(float)).score(Xt.to_numpy(float))
            rows.append({'state_id': sid, 'test': kind, 'score': float(np.median(s)),
                         'detected': int(np.mean(s > thr) > 0.5)})
    else:
        y = (train['is_reference'] == 0).astype(int)
        for kind, te in tests.items():
            Xtr, Xte = prepare(train, te, spec)
            proba, classes = _fit_proba(model_name, DEFAULTS[model_name], Xtr, y, Xte, seed)
            p1 = proba[:, classes.index(1)]
            rows.append({'state_id': sid, 'test': kind, 'score': float(p1.mean()), 'detected': int(p1.mean() > 0.5)})
    return rows


def run_detection_cv(df, spec, model_name, novelty=False, seed=5730, n_jobs=8, extra_test=None):
    res = Parallel(n_jobs=n_jobs)(delayed(_detect_fold)(df, s, spec, model_name, novelty, seed, extra_test)
                                  for s in df['state_id'].unique())
    pred = pd.DataFrame([r for rr in res for r in rr])
    truth = _state_truth(df)
    for c in ('day', 'position_cm', 'mass_g', 'is_reference'):
        pred[c] = pred['state_id'].map(truth[c])
    pred['true'] = 1 - pred['is_reference']
    pred['model'], pred['features'] = model_name, spec.name
    return pred
