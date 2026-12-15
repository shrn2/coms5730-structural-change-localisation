"""State-level metrics, uncertainty and plots."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score)

POSITIONS = [40, 60, 80, 100, 120]


def classification_metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    _, _, fw, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    return {'accuracy': accuracy_score(y_true, y_pred), 'precision_macro': p, 'recall_macro': r,
            'f1_macro': f, 'f1_weighted': fw}


def localisation_metrics(pred: pd.DataFrame) -> dict:
    y, p = pred['true'].astype(float).to_numpy(), pred['pred'].astype(float).to_numpy()
    m = classification_metrics(y, p)
    m['mean_abs_error_cm'] = float(np.mean(np.abs(y - p)))
    m['within_20cm'] = float(np.mean(np.abs(y - p) <= 20))
    m['n_states'] = len(pred)
    return m


def detection_metrics(pred: pd.DataFrame) -> dict:
    main = pred[pred['test'] == 'main']
    y, s, d = main['true'].to_numpy(), main['score'].to_numpy(), main['detected'].to_numpy()
    out = {'auc': roc_auc_score(y, s) if len(set(y)) == 2 else np.nan,
           'balanced_accuracy': balanced_accuracy_score(y, d),
           'detection_rate': float(d[y == 1].mean()), 'false_alarms_ref': f'{int(d[y == 0].sum())}/{int((y == 0).sum())}'}
    cd = pred[pred['test'] == 'cross_day']
    if len(cd):
        out['false_alarms_cross_day_ref'] = f"{int(cd['detected'].sum())}/{len(cd)}"
    return out


def bootstrap_ci(pred: pd.DataFrame, fn, n_boot: int = 2000, seed: int = 5730, alpha: float = 0.05):
    """Percentile CI from resampling structural states (not windows) with replacement."""
    rng = np.random.default_rng(seed)
    vals = []
    idx = np.arange(len(pred))
    for _ in range(n_boot):
        b = pred.iloc[rng.choice(idx, len(idx), replace=True)]
        try:
            vals.append(fn(b))
        except ValueError:
            continue
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def acc_fn(p):
    return float((p['pred'].astype(float) == p['true'].astype(float)).mean())


def f1_fn(p):
    return float(f1_score(p['true'].astype(float), p['pred'].astype(float), average='macro', zero_division=0))


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01, n10 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 > 0 else 1.0
    return {'a_only_correct': n01, 'b_only_correct': n10, 'p_value': float(p)}


def per_mass_accuracy(pred: pd.DataFrame) -> pd.Series:
    return (pred['pred'].astype(float) == pred['true'].astype(float)).groupby(pred['mass_g']).mean()


def save_confusion(y_true, y_pred, title, out_path, labels=None):
    labels = labels or sorted(pd.unique(pd.Series(list(y_true) + list(y_pred))).tolist())
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('Predicted position (cm)'); ax.set_ylabel('True position (cm)')
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_rf_importance(pipe, feature_names, out_csv, out_png, top_n=25):
    model = pipe.named_steps.get('model')
    if model is None or not hasattr(model, 'feature_importances_'):
        return
    s = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    s.rename('importance').to_csv(out_csv)
    top = s.head(top_n).sort_values()
    fig, ax = plt.subplots(figsize=(8, max(5, top_n * 0.22)))
    top.plot(kind='barh', ax=ax)
    ax.set_xlabel('Feature importance (mean decrease in impurity)')
    ax.set_title('Random Forest feature importance')
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
