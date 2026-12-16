#!/usr/bin/env python3
"""Compare RBF pseudo-GL and reference R-learner routing on paired splits."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
PREDICTOR = BASE / 'run_residual_comparison.py'
METHODS = ('RBF residual', 'R-learner')
RATIOS = np.linspace(.2, .8, 61)
NORMALIZER = .03523782 * 500
DEFAULT_OUTPUT = BASE/'result_rbf_dynamic'


def rbf_parameters(n, total_rows, test_rows=500):
    """Interpolate routing-selected RBF settings by the GS training fraction."""
    available = total_rows - test_rows
    if not 0 < n < available:
        raise ValueError(f'n must be between 1 and {available - 1}')
    fraction = n / available
    gamma_start, gamma_end = 300 / 4488.0, 500 / 4488.0
    alpha_start, alpha_end = 750 / 4488.0, 1000 / 4488.0
    tg = float(np.clip((fraction - gamma_start) / (gamma_end - gamma_start), 0, 1))
    ta = float(np.clip((fraction - alpha_start) / (alpha_end - alpha_start), 0, 1))
    alpha = float(np.exp((1 - ta) * np.log(1.0) + ta * np.log(0.3)))
    gamma = float(np.exp((1 - tg) * np.log(0.03) + tg * np.log(0.01)))
    return round(alpha, 8), round(gamma, 8)


def fit_tuned_residual(features, target, n, total_rows, test_rows=500):
    alpha, gamma = rbf_parameters(n, total_rows, test_rows)
    model = make_pipeline(StandardScaler(), KernelRidge(kernel='rbf', alpha=alpha, gamma=gamma))
    return model.fit(features, target)


def load_reference():
    spec = importlib.util.spec_from_file_location('residual_predictor', PREDICTOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fit_pb, namespace = module.load_sources()
    names = {'DRLearner', 'train_weighted_drlearner', 'train_weighted_rlearner',
             'evaluate_total_efficiency_vs_ratio', 'calculate_efficiency_gain_results'}
    tree = ast.parse(module.R_SOURCE.read_text(encoding='utf-8'))
    nodes = [node for node in tree.body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    if {node.name for node in nodes} != names:
        raise ValueError('Missing reference definitions')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(module.R_SOURCE), 'exec'), namespace)
    return module, fit_pb, namespace


def final_rf(x, y):
    # Exact eta(q) regressor settings from train_weighted_rlearner.
    return RandomForestRegressor(n_estimators=100, max_depth=20,
                                 max_features='sqrt', random_state=42).fit(x, y)


def export_results(output, n, records, ref):
    raw = pd.DataFrame(records)
    raw.to_csv(output/f'{n}G_individual_runs.csv', index=False)
    results = {}
    for method in (*METHODS, 'Random'):
        groups = [g.sort_values('ratio') for _, g in raw[raw.method == method].groupby('seed')]
        results[method] = {'ratios': [g.ratio.to_numpy() for g in groups],
                           'total_efficiencies': [g.total_efficiency.to_numpy() for g in groups]}
    gains = ref['calculate_efficiency_gain_results'](results, (*METHODS, 'Random'))
    curves, summary = [], []
    fig, ax = plt.subplots(figsize=(8, 8))
    integrate = getattr(np, 'trapezoid', np.trapz)
    for method, color in zip(METHODS, ('#E74C3C', '#3498DB')):
        q = gains[method]['ratios']; g = gains[method]['efficiency_gains']
        if not len(q):
            continue
        ax.plot(q, g/NORMALIZER, label=method, color=color, linewidth=3)
        curves.extend({'method': method, 'ratio': float(r), 'efficiency_gain': float(v),
                       'normalized_gain': float(v/NORMALIZER),
                       'valid_runs': int(((raw.method == method)&np.isclose(raw.ratio, r)).sum())}
                      for r, v in zip(q, g))
        best = int(np.argmax(g))
        summary.append({'n_gs': n, 'method': method, 'runs': raw.seed.nunique(),
                        'auc_median_curve': float(integrate(g, q)),
                        'normalized_auc_median_curve': float(integrate(g/NORMALIZER, q)),
                        'max_normalized_gain': float(g[best]/NORMALIZER), 'best_ratio': float(q[best])})
    ax.set(xlabel='Primary Model Usage Ratio', ylabel='Efficiency Gain', xlim=(.2, .8))
    ax.axhline(0, color='gray', linestyle=':', alpha=.7)
    ax.grid(alpha=.3); ax.set_facecolor('#FAFAFA'); ax.legend()
    fig.tight_layout(); fig.savefig(output/f'{n}G_comparison.png', dpi=300); plt.close(fig)
    pd.DataFrame(curves).to_csv(output/f'{n}G_curves.csv', index=False)
    pd.DataFrame(summary).to_csv(output/f'{n}G_summary.csv', index=False)


def main(args):
    module, fit_pb, ref = load_reference()
    data_path = args.data or BASE.parent / 'dataset' / 'PRBench_602_v1' / 'data 2' / 'PRBench_602_PC50_varstd.csv'
    data = pd.read_csv(data_path)
    x = data[[f'embd.PC{i}' for i in range(1, 51)]].to_numpy(float)
    gl, pb = data.GL.to_numpy(float), data.PL.to_numpy(float)
    if not all(np.isfinite(v).all() for v in (x, gl, pb)):
        raise ValueError('Nonfinite data')
    if args.runs < 1 or any(n < 5 or n >= len(data)-500 for n in args.n):
        raise ValueError('Invalid runs or n')
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f'Output already exists; choose a new --output to preserve files: {output}')
    output.mkdir(parents=True)
    manifest = {'n': args.n, 'runs': args.runs, 'seed_start': args.seed, 'test_size': 500,
                'rbf_pseudo_GL': 'actual_PB + residual(features,predicted_PB)',
                'rbf_parameters_by_n': {str(n): dict(zip(('alpha', 'gamma'), rbf_parameters(n, len(data)))) for n in args.n},
                'rbf_parameter_rule': 'GS fraction n / (total_rows - 500); log interpolation at 300, 500, 750, 1000 over 4488',
                'rlearner_pseudo_GL': 'actual_PB + reference_RLearner_residual(features)',
                'aggregation': '(method median total efficiency - random median total efficiency) / (0.03523782*500)',
                'sources': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (Path(__file__), PREDICTOR, module.PB_SOURCE, module.R_SOURCE, data_path)}}
    (output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    for n in args.n:
        records = []
        for run in range(args.runs):
            seed = args.seed+run
            np.random.seed(seed)
            indices = np.random.permutation(len(data))
            test, gs, pref = indices[:500], indices[500:500+n], indices[500+n:]
            prefix = output/f'{n}G_seed{seed}'
            np.savez_compressed(str(prefix)+'_split.npz', test_csv_rows=test+2,
                                gs_csv_rows=gs+2, pb_csv_rows=pref+2)
            pb_model, _ = fit_pb(x[pref], pb[pref], seed=seed)
            pb_gs = pb_model.predict(x[gs])
            residual_model = fit_tuned_residual(np.c_[x[gs], pb_gs], gl[gs]-pb_gs, n, len(data))
            pb_pref = pb_model.predict(x[pref])
            delta = residual_model.predict(np.c_[x[pref], pb_pref])
            # Both methods add their correction to the observed PB label.
            # Predicted PB remains an input to the previously trained RBF
            # residual model; it is not the pseudo-GL baseline here.
            pseudo_gl = pb[pref]+delta
            own = final_rf(np.vstack([x[gs], x[pref]]), np.r_[gl[gs], pseudo_gl])
            splits = {'golden_train_embeddings': x[gs], 'golden_train_labels': gl[gs],
                      'preference_train_embeddings': x[pref], 'preference_train_labels': pb[pref]}
            rmodel, _ = ref['train_weighted_rlearner'](splits, lambda_weight=1.)
            pd.DataFrame({'csv_row': pref+2, 'actual_PB': pb[pref], 'predicted_PB': pb_pref,
                          'predicted_residual': delta, 'pseudo_GL': pseudo_gl}).to_csv(str(prefix)+'_pseudo_GL.csv', index=False)
            pd.DataFrame({'csv_row': test+2, 'GL': gl[test],
                          'rbf_router_prediction': own.predict(x[test]),
                          'rlearner_router_prediction': rmodel.predict(x[test])}).to_csv(str(prefix)+'_test_predictions.csv', index=False)
            test_data = {'test_embeddings': x[test], 'test_labels': gl[test]}
            for method, model in zip((*METHODS, 'Random'), (own, rmodel, None)):
                q, total = ref['evaluate_total_efficiency_vs_ratio'](model, test_data)
                for ratio in RATIOS:
                    if ratio <= max(q):
                        records.append({'n_gs': n, 'n_pb': len(pref), 'n_test': 500,
                                        'seed': seed, 'method': method, 'ratio': float(ratio),
                                        'total_efficiency': float(np.interp(ratio, q, total))})
            pd.DataFrame(records).to_csv(output/f'{n}G_individual_runs.csv', index=False)
            print(f'n={n} round={run+1}/{args.runs} seed={seed} saved', flush=True)
        export_results(output, n, records, ref)
    print(f'Results: {output}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n', type=int, nargs='+', default=[100, 500, 1000])
    p.add_argument('--runs', type=int, default=200)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--data', type=Path)
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    main(p.parse_args())
