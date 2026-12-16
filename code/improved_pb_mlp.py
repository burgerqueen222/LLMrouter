"""GS-only cross-validation of PB calibration and regularized residual models.

PB fitting remains exclusively on the preference pool. Selection never receives
test labels. Returned scores are on the original GL scale, without clipping.
"""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class PBResidualRegressor(RegressorMixin, BaseEstimator):
    """Calibrate PB first, then regularize a PC-based correction toward zero."""
    def __init__(self, alpha=10.):
        self.alpha = alpha

    def fit(self, x, y):
        self.calibrator_ = make_pipeline(StandardScaler(), Ridge(alpha=1.))
        self.calibrator_.fit(x[:, -1:], y)
        residual = y - self.calibrator_.predict(x[:, -1:])
        model = KernelRidge(alpha=self.alpha, kernel='rbf', gamma=.01)
        self.correction_ = make_pipeline(StandardScaler(), model)
        self.correction_.fit(x[:, :-1], residual)
        return self

    def predict(self, x):
        return self.calibrator_.predict(x[:, -1:]) + self.correction_.predict(x[:, :-1])


class PBCalibrator(RegressorMixin, BaseEstimator):
    def fit(self, x, y):
        self.model_ = make_pipeline(StandardScaler(), Ridge(alpha=1.)).fit(x[:, -1:], y)
        return self

    def predict(self, x):
        return self.model_.predict(x[:, -1:])


def candidates(seed):
    """Two fixed candidates; seed is retained for caller compatibility."""
    return {
        'pb_calibration': PBCalibrator(),
        'pb_residual_kernel_10': PBResidualRegressor(alpha=10.),
    }


def routing_score(y, prediction):
    """Area under total GL selected at fixed quotas .2-.8; sign independent."""
    quotas = np.linspace(.2, .8, 61)
    cumulative = np.r_[0., np.cumsum(y[np.argsort(-prediction, kind='stable')])]
    curve = np.interp(quotas, np.arange(len(y)+1)/len(y), cumulative) / len(y)
    return float(np.trapezoid(curve, quotas))


def fit_improved(x, y, seed=42):
    """Select with three folds within the n available GS rows, then refit."""
    folds = list(KFold(n_splits=3, shuffle=True, random_state=seed).split(x))
    options = candidates(seed)
    report = []
    for name, estimator in options.items():
        scores = []
        for train, valid in folds:
            model = clone(estimator).fit(x[train], y[train])
            prediction = model.predict(x[valid])
            if not np.isfinite(prediction).all():
                raise ValueError(f'Nonfinite validation predictions: {name}')
            scores.append(routing_score(y[valid], prediction))
        report.append({'candidate': name, 'cv_routing_auc': float(np.mean(scores))})
    winner = max(report, key=lambda row: row['cv_routing_auc'])['candidate']
    model = options[winner].fit(x, y)
    return model, {'selected': winner, 'validation': report}
