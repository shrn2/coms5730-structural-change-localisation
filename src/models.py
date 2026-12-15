"""Model factories, hyperparameter grids and one-class (novelty) detectors."""
from __future__ import annotations
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.covariance import LedoitWolf
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

ML_MODELS = ('logistic', 'random_forest', 'gradient_boosting')
GRIDS = {
    'logistic': [{'C': c} for c in (0.01, 0.1, 1.0, 10.0, 100.0)],
    'random_forest': [{'max_depth': d} for d in (2, 4, 8, None)],
    'gradient_boosting': [{'learning_rate': lr, 'max_depth': d} for lr in (0.05, 0.1) for d in (2, 3)],
    # Gaussian generative classifiers (used in scripts/12_assumption_checks.py only)
    'lda': [{'shrinkage': s} for s in (None, 0.1, 0.5, 'auto')],
    'qda': [{'reg_param': r} for r in (0.01, 0.1, 0.3, 0.6, 0.9)],
}
DEFAULTS = {'logistic': {'C': 1.0}, 'random_forest': {'max_depth': None},
            'gradient_boosting': {'learning_rate': 0.1, 'max_depth': 3}, 'mlp': {},
            'lda': {'shrinkage': 'auto'}, 'qda': {'reg_param': 0.1}}


def make_model(name: str, params: dict | None = None, random_state: int = 5730):
    p = {**DEFAULTS.get(name, {}), **(params or {})}
    imp = ('impute', SimpleImputer(strategy='median'))
    if name == 'logistic':
        return Pipeline([imp, ('scale', StandardScaler()),
                         ('model', LogisticRegression(max_iter=5000, class_weight='balanced', C=p['C']))])
    if name == 'random_forest':
        return Pipeline([imp, ('model', RandomForestClassifier(
            n_estimators=300, max_features='sqrt', class_weight='balanced', max_depth=p['max_depth'],
            random_state=random_state, n_jobs=1))])
    if name == 'gradient_boosting':
        return Pipeline([imp, ('model', HistGradientBoostingClassifier(
            learning_rate=p['learning_rate'], max_depth=p['max_depth'], max_iter=p.get('max_iter', 150),
            early_stopping=False, class_weight='balanced', random_state=random_state))])
    if name == 'lda':      # shared class covariance (Ledoit-Wolf or fixed shrinkage) -> linear boundaries
        return Pipeline([imp, ('scale', StandardScaler()), ('model', LinearDiscriminantAnalysis(
            solver='lsqr', shrinkage=p['shrinkage'], priors=None))])
    if name == 'qda':      # one covariance per class -> quadratic boundaries
        return Pipeline([imp, ('scale', StandardScaler()), ('model', QuadraticDiscriminantAnalysis(
            reg_param=p['reg_param']))])
    if name == 'mlp':
        return Pipeline([imp, ('scale', StandardScaler()), ('model', MLPClassifier(
            hidden_layer_sizes=(32,), alpha=1e-2, max_iter=2000, random_state=random_state))])
    raise ValueError(name)


class MahalanobisDetector(BaseEstimator):
    """Mahalanobis squared distance to the reference distribution (Ledoit-Wolf covariance)."""

    def fit(self, X, y=None):
        self.cov_ = LedoitWolf().fit(X)
        return self

    def score(self, X):
        return self.cov_.mahalanobis(X)


class _SklearnNovelty(BaseEstimator):
    def __init__(self, kind='ocsvm', random_state=5730):
        self.kind, self.random_state = kind, random_state

    def fit(self, X, y=None):
        self.m_ = (OneClassSVM(nu=0.05, gamma='scale') if self.kind == 'ocsvm'
                   else IsolationForest(n_estimators=300, random_state=self.random_state))
        self.m_.fit(X)
        return self

    def score(self, X):
        return -(self.m_.decision_function(X) if self.kind == 'ocsvm' else self.m_.score_samples(X))


NOVELTY_MODELS = ('mahalanobis', 'one_class_svm', 'isolation_forest')


class NoveltyPipeline:
    """Impute + standardise on reference data, then score (higher = more anomalous)."""

    def __init__(self, name, random_state=5730):
        self.name = name
        self.det = (MahalanobisDetector() if name == 'mahalanobis' else
                    _SklearnNovelty('ocsvm' if name == 'one_class_svm' else 'iforest', random_state))

    def fit(self, X):
        self.imp = SimpleImputer(strategy='median').fit(X)
        Z = self.imp.transform(X)
        self.mu, sd = Z.mean(axis=0), Z.std(axis=0)
        self.sd = np.where(sd > 1e-12, sd, 1.0)
        self.det.fit((Z - self.mu) / self.sd)
        return self

    def score(self, X):
        return self.det.score((self.imp.transform(X) - self.mu) / self.sd)
