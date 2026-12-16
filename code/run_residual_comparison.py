#!/usr/bin/env python3
"""Paired residual prediction comparison; test labels are evaluation-only."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
PB_SOURCE = BASE / 'pb_predictor.py'
R_SOURCE = BASE / 'PC50_varstd_RF_100G.py'
DEFAULT_DATA = BASE.parent / 'dataset' / 'PRBench_602_v1' / 'data 2' / 'PRBench_602_PC50_varstd.csv'


def load_sources():
    spec = importlib.util.spec_from_file_location('original_pb_predictor', PB_SOURCE)
    pb_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pb_module)
    # Execute the exact reference definitions without importing unused torch,
    # tabpfn or running the original experiment entry point.
    tree = ast.parse(R_SOURCE.read_text(encoding='utf-8'))
    wanted = {'RLearner', 'create_random_forest_models'}
    nodes = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in wanted]
    if {node.name for node in nodes} != wanted:
        raise ValueError('Reference R-learner definitions not found')
    namespace = dict(np=np, BaseEstimator=BaseEstimator, RegressorMixin=RegressorMixin,
                     RandomForestRegressor=RandomForestRegressor)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(R_SOURCE), 'exec'), namespace)
    return pb_module.fit_pb_predictor, namespace


def fit_residual(features, target, seed):
    """Fit RBF kernel ridge with fixed hyperparameters."""
    model = make_pipeline(StandardScaler(),
                          KernelRidge(kernel='rbf', alpha=10., gamma=.002))
    model.fit(features, target)
    return model, [{'parameters': "{'kernel': 'rbf', 'alpha': 10.0, 'gamma': 0.002}",
                    'selection': 'fixed; no cross-validation'}]


def mse(a, b):
    return float(np.mean((np.asarray(a) - np.asarray(b)) ** 2))


def main(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.data)
    columns = [f'embd.PC{i}' for i in range(1, 51)]
    x = data[columns].to_numpy(float)
    gl, pb = data.GL.to_numpy(float), data.PL.to_numpy(float)
    if not all(np.isfinite(v).all() for v in (x, gl, pb)):
        raise ValueError('Nonfinite data')
    if args.runs < 1 or not 1 <= args.test_size < len(data):
        raise ValueError('Invalid runs or test size')
    if any(n < 5 or n >= len(data)-args.test_size for n in args.n):
        raise ValueError('n must be >=5 and leave a nonempty PB pool')
    fit_pb, ref = load_sources()
    manifest = {'data': str(args.data.resolve()), 'n': args.n, 'runs': args.runs,
                'seed_start': args.seed, 'test_size': args.test_size,
                'true_residual': 'GL - PL', 'own_training_target': 'GL - predicted_PB',
                'sources': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (args.data, PB_SOURCE, R_SOURCE)}}
    (output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    metrics = []
    for n in args.n:
        for run in range(args.runs):
            seed = args.seed + run
            index = np.random.RandomState(seed).permutation(len(data))
            test = index[:args.test_size]
            gs = index[args.test_size:args.test_size+n]
            pref = index[args.test_size+n:]
            prefix = output/f'{n}G_seed{seed}'
            # Split is shared by both methods; GL outside gs is never fitted.
            np.savez_compressed(str(prefix)+'_split.npz', test_csv_rows=test+2,
                                gs_csv_rows=gs+2, pb_csv_rows=pref+2)
            pb_model, _ = fit_pb(x[pref], pb[pref], seed=seed)
            pb_gs, pb_test = pb_model.predict(x[gs]), pb_model.predict(x[test])
            own, cv_report = fit_residual(np.c_[x[gs], pb_gs], gl[gs]-pb_gs, seed)
            own_prediction = own.predict(np.c_[x[test], pb_test])
            combined_x = np.vstack([x[gs], x[pref]])
            combined_y = np.r_[gl[gs], pb[pref]]
            treatment = np.r_[np.ones(n), np.zeros(len(pref))].astype(int)
            models = ref['create_random_forest_models'](*combined_x.shape)
            r_model = ref['RLearner'](*models).fit(combined_x, combined_y, treatment)
            r_prediction = r_model.predict(x[test])
            truth = gl[test]-pb[test]
            predicted_pb_target = gl[test]-pb_test
            predictions = pd.DataFrame({'csv_row': test+2, 'GL': gl[test], 'PL': pb[test],
                'predicted_PB': pb_test, 'true_residual_GL_minus_PL': truth,
                'target_GL_minus_predicted_PB': predicted_pb_target,
                'own_residual': own_prediction, 'rlearner_residual': r_prediction})
            predictions.to_csv(str(prefix)+'_predictions.csv', index=False)
            Path(str(prefix)+'_cv.json').write_text(json.dumps(cv_report, indent=2))
            for method, prediction in [('PB_then_residual', own_prediction), ('R-learner', r_prediction)]:
                if not np.isfinite(prediction).all():
                    raise ValueError('Nonfinite prediction')
                row = {'n_gs': n, 'n_pb': len(pref), 'n_test': len(test), 'seed': seed,
                       'method': method, 'mse_true_residual': mse(prediction, truth),
                       'mse_GL_minus_predicted_PB': mse(prediction, predicted_pb_target),
                       'pb_predictor_test_mse': mse(pb_test, pb[test]),
                       'selected_residual_model': str(own) if method == 'PB_then_residual' else 'Reference RLearner',
                       'zero_residual_mse': mse(np.zeros(len(test)), truth)}
                metrics.append(row)
                print(f'n={n} seed={seed} {method}: true residual MSE={row["mse_true_residual"]:.6f}', flush=True)
            # Preserve each completed round immediately.
            frame = pd.DataFrame(metrics)
            frame.to_csv(output/'mse_results.csv', index=False)
            frame.groupby(['n_gs', 'method']).mse_true_residual.agg(['mean', 'std', 'count']).to_csv(output/'mse_summary.csv')
    print(f'Results: {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, nargs='+', default=[100])
    parser.add_argument('--runs', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--test-size', type=int, default=500)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, default=BASE/'result')
    main(parser.parse_args())
