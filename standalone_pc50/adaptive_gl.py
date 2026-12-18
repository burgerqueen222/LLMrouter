"""Add GS-only leave-one-out parameter selection to the standalone router."""
import numpy as np
from scipy.linalg import eigh

from standalone_pc50.model import (
    HealthBenchKernelRouter, fit_kernel_map, gl_kernel, preference_system,
    preference_weights, transform_kernel_map,
)


def loo_options(kernel, targets, pb, penalties, slopes):
    """Exact leave-one-out errors with an unpenalized intercept, for a fixed kernel."""
    values, vectors = eigh(kernel, check_finite=False)
    values = np.maximum(values, 0.)
    projected = vectors.T @ np.column_stack((targets, pb, np.ones(len(targets))))
    squares = vectors**2
    for penalty in penalties:
        inverse = 1 / (values + penalty)
        gold, pref, ones = (vectors @ (inverse[:,None]*projected)).T
        diagonal = squares @ inverse - ones**2 / ones.sum()
        gold = (gold - ones * (gold.sum()/ones.sum())) / diagonal
        pref = (pref - ones * (pref.sum()/ones.sum())) / diagonal
        for slope in slopes:
            errors = gold - slope * pref
            yield float(errors @ errors / len(errors)), penalty, slope


def kernel_candidates(pcs, train, seed, designs):
    """Build all candidate features using only the training pool for bandwidths."""
    return {name: transform_kernel_map(pcs, fit_kernel_map(pcs, train, seed, name))
            for name in designs}


def pb_scores(basis, pref, queries, labels, alpha, encoding):
    mean, target_mean, gram, rhs = preference_system(basis[pref], labels)
    weights = preference_weights(gram, rhs, alpha)[:,encoding]
    return (basis[queries] - mean) @ weights + target_mean[encoding]


def fit_gl(basis, gs, test, gold, predicted_pb, mode, strengths, penalties, slopes):
    """Fit the original GL formula and optionally select parameters by exact GS LOOCV."""
    router = HealthBenchKernelRouter()
    rows = np.r_[gs, test]
    centered = predicted_pb - predicted_pb[:len(gs)].mean()
    deviation = max(predicted_pb[:len(gs)].std(), 1e-8)
    adjusted = centered / deviation if mode == 'standardized' else centered
    semantic = basis[rows] @ basis[gs].T
    interaction = np.outer(adjusted, adjusted[:len(gs)]) * (1. + semantic)
    error, strength, penalty, slope = select_gl(
        semantic[:len(gs)], interaction[:len(gs)], gold, centered[:len(gs)], strengths, penalties, slopes)
    kernel = semantic + strength * interaction
    scores = router.route(kernel, centered, gold, slope, penalty)
    return scores, dict(cv_mse=error, interaction=strength, gl_penalty=penalty,
                        prior_slope=slope)


def select_gl(semantic, interaction, gold, centered_pb, strengths, penalties, slopes,
              *, prior_at_zero_interaction=False):
    candidates = (
        (error, strength, penalty, slope)
        for strength in strengths
        for error, penalty, slope in loo_options(
            semantic + strength * interaction, gold, centered_pb, penalties,
            slopes if strength > 0 or prior_at_zero_interaction else (0.,))
    )
    return min(candidates, key=lambda entry: entry[0])


def search_space(mode, slope_rule, prior):
    strengths = (0., .03, .12, .5, 1., 3.) if mode == 'standardized' else (0., 1., 5., 25.)
    slopes = {'none': (0.,), 'select': (0., .35, 1., 2., 8.), 'fixed': (prior,)}[slope_rule]
    return strengths, (.3, .5, 1., 2., 3., 5., 10.), slopes


class AdaptivePC50Router(HealthBenchKernelRouter):
    """Train the same PB and GL stages with an optional adaptive GL configuration."""

    def fit(self, gs_pcs, gs_gl, pb_pcs, pb_labels, *, config, adaptation=None, seed=42):
        self.adaptive_ = adaptation is not None
        if not self.adaptive_:
            return super().fit(gs_pcs, gs_gl, pb_pcs, pb_labels, config=config, seed=seed)
        design, encoding, pb_alpha, self.mode_, slope_rule = adaptation
        pcs = np.vstack((gs_pcs, pb_pcs))
        if pcs.shape[1] != 50 or not np.isfinite(pcs).all():
            raise ValueError('Expected 50 finite PC features per row')
        self.feature_map_ = fit_kernel_map(pcs, np.arange(len(pcs)), seed, design)
        features = transform_kernel_map(pcs, self.feature_map_)
        self.gs_features_, pb_features = np.split(features, [len(gs_pcs)])
        self.pb_feature_mean_, means, gram, rhs = preference_system(pb_features, pb_labels)
        self.pb_coef_ = preference_weights(gram, rhs, pb_alpha)[:,encoding]
        self.pb_bias_ = means[encoding]
        predicted_pb = self._predict_pb(self.gs_features_)
        self.pb_mean_ = predicted_pb.mean()
        centered = predicted_pb - self.pb_mean_
        self.pb_scale_ = max(predicted_pb.std(), 1e-8) if self.mode_ == 'standardized' else 1.
        self.gs_pb_ = centered / self.pb_scale_
        semantic = self.gs_features_ @ self.gs_features_.T
        interaction = np.outer(self.gs_pb_, self.gs_pb_) * (1. + semantic)
        prior = config.get('adaptive_prior_slope', config['prior_slope'])
        _, self.strength_, penalty, self.slope_ = select_gl(
            semantic, interaction, gs_gl, centered,
            *search_space(self.mode_, slope_rule, prior),
            prior_at_zero_interaction=(slope_rule == 'fixed'),
        )
        self.bias_, self.weights_ = self.ridge(semantic + self.strength_ * interaction,
                                               gs_gl - self.slope_ * centered, penalty)
        return self

    def predict(self, pcs):
        if not self.adaptive_:
            return super().predict(pcs)
        basis = transform_kernel_map(pcs, self.feature_map_)
        centered = self._predict_pb(basis) - self.pb_mean_
        kernel = gl_kernel(basis, self.gs_features_, centered / self.pb_scale_,
                           self.gs_pb_, self.strength_)
        return self.bias_ + kernel @ self.weights_ + self.slope_ * centered
