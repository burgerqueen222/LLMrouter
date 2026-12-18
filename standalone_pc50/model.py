"""Two-stage SameInputRouter with training-scaled kernels and a regularized PB prior."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist
from sklearn.preprocessing import SplineTransformer

from pc50_same_input.router import SameInputRouter


def fit_kernel_map(pcs, train, seed, design):
    """Fit a Nyström feature map using training PCs."""
    rng = np.random.default_rng(seed + 88021)
    anchors = rng.choice(train, size=min(384, len(train)), replace=False)
    pairs = rng.choice(train, size=(2, 8192))
    mean = pcs[train].mean(axis=0)
    centered = pcs - mean
    deviations = np.maximum(centered[train].std(axis=0), 1e-10)
    scale = deviations**.65 if design in ('balanced', 'local', 'hybrid') else np.ones_like(deviations)
    coordinates = centered / scale
    settings = ((8,.6), (15,.6), (30,.6), (50,.6), (15,2.), (50,2.))
    if design == 'local':
        settings = ((8,.15), (15,.25), (30,.35), (50,.45), (15,1.), (50,1.))
    if design.startswith('median'):
        dimension = int(design.removeprefix('median'))
        settings = tuple((size, .35) for size in (8, 15, 30, 50) if size <= dimension)
    bandwidths = []
    for dimension, multiplier in settings:
        subset = coordinates[:, :dimension]
        squared = np.square(subset[pairs[0]] - subset[pairs[1]]).sum(axis=1)
        width = multiplier * max(np.median(squared), 1e-10)
        bandwidths.append((dimension, width))
    locations = coordinates[anchors]
    gram = cross_kernel(locations, locations, bandwidths)
    gram.flat[::len(anchors)+1] += 1e-6
    lower = np.linalg.cholesky(gram)
    spline_model = None
    if design == 'hybrid':
        spline_model = SplineTransformer(n_knots=6, degree=2, knots='quantile').fit(
            centered[train] / deviations)
    return mean, deviations, scale, locations, bandwidths, lower, spline_model


def cross_kernel(rows, anchors, bandwidths):
    kernel = np.zeros((len(rows), len(anchors)))
    for dimension, width in bandwidths:
        distances = cdist(rows[:, :dimension], anchors[:, :dimension], 'sqeuclidean')
        kernel += np.exp(-distances / width)
    return kernel / len(bandwidths)


def transform_kernel_map(pcs, state):
    mean, deviations, scale, anchors, bandwidths, lower, spline_model = state
    centered = pcs - mean
    kernel = cross_kernel(centered / scale, anchors, bandwidths)
    features = solve_triangular(lower, kernel.T, lower=True).T
    if spline_model is not None:
        spline = spline_model.transform(centered / deviations)
        features = np.column_stack((features, spline / np.sqrt(50))) / np.sqrt(2.)
    return features


def kernel_features(pcs, train, seed, design):
    return transform_kernel_map(pcs, fit_kernel_map(pcs, train, seed, design))


def preference_system(features, labels):
    mean = features.mean(axis=0)
    centered = features - mean
    target = np.column_stack((labels, np.where(labels == 0, -.55, labels)))
    target_mean = target.mean(axis=0)
    return mean, target_mean, centered.T @ centered, centered.T @ (target - target_mean)


def preference_weights(gram, rhs, penalty):
    system = gram.copy()
    system.flat[::len(system)+1] += penalty
    return cho_solve(cho_factor(system), rhs)


def preference_predictions(features, pref, queries, labels, penalties):
    """Fit PB-only ridge models, sharing the feature cross-products across candidates."""
    mean, target_mean, gram, rhs = preference_system(features[pref], labels)
    query = features[queries] - mean
    return {alpha: query @ preference_weights(gram, rhs, alpha) + target_mean for alpha in penalties}


def gl_kernel(query, gs, query_pb, gs_pb, strength):
    semantic = query @ gs.T
    interaction = np.outer(query_pb, gs_pb) * (1. + semantic)
    return semantic + strength * interaction


class HealthBenchKernelRouter(SameInputRouter):
    """Retain GL = f(PC) + a(PC) * centered predicted PB."""

    def fit(self, gs_pcs, gs_gl, pb_pcs, pb_labels, *, config, seed=42):
        pcs = np.vstack((gs_pcs, pb_pcs))
        if pcs.shape[1] != 50 or not np.isfinite(pcs).all():
            raise ValueError('Expected 50 finite PC features per row')
        self.config_ = config.copy()
        self.feature_map_ = fit_kernel_map(pcs, np.arange(len(pcs)), seed, config['design'])
        features = transform_kernel_map(pcs, self.feature_map_)
        self.gs_features_, pb_features = np.split(features, [len(gs_pcs)])
        self.pb_feature_mean_, pb_target_mean, gram, rhs = preference_system(pb_features, pb_labels)
        encoding = config['label_encoding']
        self.pb_coef_ = preference_weights(gram, rhs, config['pb_penalty'])[:, encoding]
        self.pb_bias_ = pb_target_mean[encoding]
        predicted_pb = self._predict_pb(self.gs_features_)
        self.pb_mean_ = predicted_pb.mean()
        self.gs_pb_ = predicted_pb - self.pb_mean_
        kernel = gl_kernel(self.gs_features_, self.gs_features_, self.gs_pb_, self.gs_pb_,
                           config['interaction'])
        self.bias_, self.weights_ = self.ridge(
            kernel, gs_gl - config['prior_slope'] * self.gs_pb_, config['gl_penalty'])
        return self

    def _predict_pb(self, features):
        return (features - self.pb_feature_mean_) @ self.pb_coef_ + self.pb_bias_

    def predict_pb(self, pcs):
        return self._predict_pb(transform_kernel_map(pcs, self.feature_map_))

    def predict(self, pcs):
        features = transform_kernel_map(pcs, self.feature_map_)
        centered_pb = self._predict_pb(features) - self.pb_mean_
        kernel = gl_kernel(features, self.gs_features_, centered_pb, self.gs_pb_,
                           self.config_['interaction'])
        return self.bias_ + kernel @ self.weights_ + self.config_['prior_slope'] * centered_pb

    @staticmethod
    def pair_kernels(features, gs, test, predicted_pb, strength):
        centered = predicted_pb - predicted_pb[:len(gs)].mean()
        kernel = gl_kernel(features[np.r_[gs, test]], features[gs], centered,
                           centered[:len(gs)], strength)
        return kernel, centered

    def route(self, kernel, centered, gs_gl, prior_slope, penalty):
        targets = gs_gl - prior_slope * centered[:len(gs_gl)]
        intercept, weights = self.ridge(kernel[:len(gs_gl)], targets, penalty)
        return intercept + kernel[len(gs_gl):] @ weights + prior_slope * centered[len(gs_gl):]
