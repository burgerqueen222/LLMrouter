"""Shared data splits, reference scoring, and fixed-coefficient baselines."""
from pathlib import Path
import sys

import numpy as np
from sklearn.decomposition import PCA

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from run_fusion_comparison import RATIOS, fixed_quota_curve, rbf_weight
import run_routing_comparison as rbf
import fixed_calibration

def strict_inputs(embeddings):
    test, pool = np.split(np.random.default_rng(20261217).permutation(len(embeddings)), [121])
    pca = PCA(n_components=50, svd_solver='full').fit(embeddings[pool])
    return pca.transform(embeddings), test, pool


def strict_split(pool, n, seed):
    return np.split(np.random.RandomState(seed).permutation(pool), [n])


def auc(y, scores, seed):
    random = np.random.default_rng(seed+1000003).random(len(y))
    return np.trapezoid(fixed_quota_curve(y, scores)-fixed_quota_curve(y, random), RATIOS)


def old_predictions(x, gs, pref, test, gold, preference, seed, fit_pb, ref):
    scale = np.std(preference) / np.std(gold)
    gl = gold * scale
    model, _ = fit_pb(x[pref], preference, seed=seed)
    pgs, pp, pt = [model.predict(x[i]) for i in (gs, pref, test)]
    features = np.column_stack((x[gs], pgs))
    res = rbf.fit_tuned_residual(features, gl-pgs, len(gs), len(x), len(test))
    pseudo = pp + res.predict(np.column_stack((x[pref], pp)))
    eta = rbf.final_rf(np.vstack((x[gs], x[pref])), np.r_[gl,pseudo])
    upper, _ = fixed_calibration.fit_improved(features, gl, seed)
    w = rbf_weight(len(gs))
    scores = {'fixed': w*eta.predict(x[test]) + (1-w)*upper.predict(np.column_stack((x[test],pt)))}
    splits = dict(golden_train_embeddings=x[gs], golden_train_labels=gl,
                  preference_train_embeddings=x[pref], preference_train_labels=preference)
    for name, func in [('R','train_weighted_rlearner'),('DR','train_weighted_drlearner')]:
        model, _ = ref[func](splits, lambda_weight=1.)
        scores[name] = model.predict(x[test])
    return scores
