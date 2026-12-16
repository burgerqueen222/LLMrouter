#!/usr/bin/env python3
"""Compare fused routing with R-learner and DR-learner."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
RBF_SOURCE = BASE / 'run_routing_comparison.py'
GS_SOURCE = BASE / 'improved_pb_mlp.py'
DATA = BASE.parent / 'dataset' / 'PRBench_602_v1' / 'data 2' / 'PRBench_602_PC50_varstd.csv'
METHODS = ('Fused', 'R-learner', 'DR-learner')
RATIOS = np.linspace(.2, .8, 61)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rbf_weight(n):
    """Prespecified smooth weight, equal weights at n=250."""
    if n <= 0:
        raise ValueError('n must be positive')
    return 1.0 / (1.0 + (n / 250.0) ** 2)


def fixed_quota_curve(y, score):
    order = np.argsort(-np.asarray(score))
    cumulative = np.r_[0.0, np.cumsum(y[order])]
    return np.interp(RATIOS, np.arange(len(y) + 1) / len(y), cumulative) / len(y)


def score_run(n, n_pb, seed, y, predictions):
    random_scores = np.random.default_rng(seed + 1000003).random(len(y))
    baseline = fixed_quota_curve(y, random_scores)
    records = []
    for method, scores in zip((*METHODS, 'Random'), (*predictions, random_scores)):
        curve = fixed_quota_curve(y, scores)
        records.extend(dict(n_gs=n, n_pb=n_pb, n_test=len(y), seed=seed, method=method,
                            ratio=q, raw_gl_per_test_row=v, gain_vs_random=v-b)
                       for q, v, b in zip(RATIOS, curve, baseline))
    return records


def export_results(out, n, records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    raw = pd.DataFrame(records)
    raw.to_csv(out / f'{n}G_individual_runs.csv', index=False)
    gains = raw.pivot(index=['seed', 'method'], columns='ratio', values='gain_vs_random')
    areas = pd.Series(np.trapezoid(gains.to_numpy(), gains.columns.to_numpy(), axis=1),
                      index=gains.index, name='raw_gl_auc_vs_random')
    areas.to_csv(out / f'{n}G_per_seed_auc.csv')
    summary = areas.groupby(level='method').agg(['mean', 'count']).loc[list(METHODS)]
    summary.columns = ['mean_raw_gl_auc_vs_random', 'runs']
    summary.insert(0, 'n_gs', n)
    summary.to_csv(out / f'{n}G_summary.csv')
    curves = raw.groupby(['method', 'ratio']).gain_vs_random.mean().rename('mean_gain_vs_random')
    curves.to_csv(out / f'{n}G_curves.csv')
    fig, ax = plt.subplots(figsize=(8, 8))
    for method in METHODS:
        ax.plot(RATIOS, curves.loc[method], label=method)
    ax.set(xlabel='Primary Model Usage Ratio', ylabel='Mean raw GL gain per test row', xlim=(.2, .8))
    ax.axhline(0, color='gray', linestyle=':')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f'{n}G_comparison.png', dpi=300)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n', type=int, nargs='+', default=[100, 250, 500, 1000])
    p.add_argument('--runs', type=int, default=200)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--test-size', type=int, default=500)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--raw-labels', type=Path, help='CSV with task and raw gl (default: labels_summary_602.csv beside data)')
    p.add_argument('--output', type=Path, default=BASE / 'result_fusion')
    args = p.parse_args()
    if args.runs < 1:
        raise ValueError('runs must be positive')
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(f'Output already exists: {out}')
    data = pd.read_csv(args.data)
    x = data[[f'embd.PC{i}' for i in range(1, 51)]].to_numpy(float)
    gl, pb = data.GL.to_numpy(float), data.PL.to_numpy(float)
    if not all(np.isfinite(v).all() for v in (x, gl, pb)):
        raise ValueError('Nonfinite input data')
    test_size = args.test_size
    if not 1 <= test_size < len(data):
        raise ValueError('Test size must be positive and leave training rows')
    if any(n < 5 or n >= len(data) - test_size for n in args.n):
        raise ValueError('Each n must be >=5 and leave a nonempty PB pool')
    labels_path = args.raw_labels or args.data.with_name('labels_summary_602.csv')
    labels = pd.read_csv(labels_path).set_index('task', verify_integrity=True)
    raw_gl = labels.loc[data.task, 'gl'].to_numpy(float)
    if not np.isfinite(raw_gl).all():
        raise ValueError('Nonfinite raw GL')
    rbf = load_module('reference_rbf', RBF_SOURCE)
    gs_method = load_module('reference_gs_model', GS_SOURCE)
    pb_module, fit_pb, ref = rbf.load_reference()
    out.mkdir(parents=True)
    manifest = {'data': str(args.data.resolve()), 'n': args.n, 'runs': args.runs,
                'seed_start': args.seed, 'test_size': test_size,
                'methods': [*METHODS, 'Random'],
                'fusion_level': 'final GL routing predictions',
                'fusion_rule': 'RBF_weight=1/(1+(n_gs/250)^2); GS_weight=1-RBF_weight',
                'rbf_pseudo_GL': 'predicted PB + RBF residual(features,predicted PB)',
                'gs_method': 'fit_improved(features,predicted PB -> GL), three-fold GS CV',
                'aggregation': 'mean per-seed raw GL gain AUC vs shared Random(seed+1000003), fixed quotas .20-.80',
                'rbf_parameters_by_n': {str(n): dict(zip(('alpha', 'gamma'), rbf.rbf_parameters(n, len(data), test_size))) for n in args.n},
                'sources': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                            for path in (Path(__file__), RBF_SOURCE, GS_SOURCE, pb_module.PB_SOURCE,
                                         pb_module.R_SOURCE, args.data, labels_path)}}
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    for n in args.n:
        records, selection_rows = [], []
        weight = rbf_weight(n)
        for run in range(args.runs):
            seed = args.seed + run
            np.random.seed(seed)
            indices = np.random.permutation(len(data))
            test, gs, pref = np.split(indices, [test_size, test_size + n])
            prefix = out / f'{n}G_seed{seed}'
            np.savez_compressed(str(prefix) + '_split.npz', test_csv_rows=test+2,
                                gs_csv_rows=gs+2, pb_csv_rows=pref+2)
            pb_model, _ = fit_pb(x[pref], pb[pref], seed=seed)
            pb_gs, pb_pref, pb_test = (pb_model.predict(x[rows]) for rows in (gs, pref, test))
            residual = rbf.fit_tuned_residual(np.c_[x[gs], pb_gs], gl[gs]-pb_gs, n, len(data), test_size)
            delta = residual.predict(np.c_[x[pref], pb_pref])
            pseudo_gl = pb_pref + delta
            rbf_router = rbf.final_rf(np.vstack([x[gs], x[pref]]), np.r_[gl[gs], pseudo_gl])
            gs_router, selection = gs_method.fit_improved(np.c_[x[gs], pb_gs], gl[gs], seed=seed)
            rbf_pred = rbf_router.predict(x[test])
            gs_pred = gs_router.predict(np.c_[x[test], pb_test])
            fused_pred = weight * rbf_pred + (1 - weight) * gs_pred
            splits = {'golden_train_embeddings': x[gs], 'golden_train_labels': gl[gs],
                      'preference_train_embeddings': x[pref], 'preference_train_labels': pb[pref]}
            rmodel, _ = ref['train_weighted_rlearner'](splits, lambda_weight=1.)
            drmodel, _ = ref['train_weighted_drlearner'](splits, lambda_weight=1.)
            r_pred = rmodel.predict(x[test])
            dr_pred = drmodel.predict(x[test])
            selection_rows.append({'n_gs': n, 'seed': seed, 'rbf_weight': weight,
                                   'gs_weight': 1-weight, 'gs_selected': selection['selected'],
                                   'gs_cv_report': json.dumps(selection['validation'])})
            pd.DataFrame({'csv_row': pref+2, 'actual_PB': pb[pref], 'predicted_PB': pb_pref,
                          'rbf_residual': delta, 'rbf_pseudo_GL': pseudo_gl}).to_csv(str(prefix)+'_pseudo_GL.csv', index=False)
            pd.DataFrame({'csv_row': test+2, 'GL': gl[test], 'rbf_prediction': rbf_pred,
                          'gs_prediction': gs_pred, 'fused_prediction': fused_pred,
                          'rlearner_prediction': r_pred,
                          'drlearner_prediction': dr_pred}).to_csv(str(prefix)+'_test_predictions.csv', index=False)
            records.extend(score_run(n, len(pref), seed, raw_gl[test], (fused_pred, r_pred, dr_pred)))
            pd.DataFrame(selection_rows).to_csv(out / f'{n}G_model_selection.csv', index=False)
            print(f'n={n} round={run+1}/{args.runs} seed={seed} w_RBF={weight:.4f} GS_model={selection["selected"]}', flush=True)
        export_results(out, n, records)
    print(f'Results: {out}', flush=True)


if __name__ == '__main__':
    main()
