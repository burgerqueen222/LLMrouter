"""Fixed PB predictor: ExtraTreesRegressor with min_samples_leaf=8.

The tree parameters match the extra_trees_leaf8 candidate in
pb accurate predict/train_pl_regression.py. Only the supplied PB pool is used.
"""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_pb_predictor(x, y, seed=42):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or x.shape[1] != 50 or not np.isfinite(x).all():
        raise ValueError('PB features must be a finite (n, 50) matrix.')
    if not np.isfinite(y).all() or not set(np.unique(y)).issubset({-1., 0., 1.}):
        raise ValueError('PB labels must be -1, 0, 1.')
    if len(y) == 0:
        raise ValueError('PB training pool must not be empty.')

    model = make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        ExtraTreesRegressor(
            n_estimators=250,
            min_samples_leaf=8,
            max_features=1.,
            n_jobs=-1,
            random_state=seed,
        ),
    )
    model.fit(x, y)
    report = {
        'model': 'extra_trees_leaf8',
        'n_pb': len(y),
        'parameters': {
            'n_estimators': 250,
            'min_samples_leaf': 8,
            'max_features': 1.0,
            'random_state': seed,
        },
    }
    return model, report
