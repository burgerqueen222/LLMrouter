"""Evaluate the frozen standalone PC50 model against archived R and DR on paired splits."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from standalone_pc50.adaptive_gl import AdaptivePC50Router
from standalone_pc50.model import HealthBenchKernelRouter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'pc50_same_input'))
from reference import auc

PRBENCH_DATA = ROOT / 'dataset' / 'PRBench_602_v1' / 'data 2'
PRBENCH_REFERENCE = ROOT / 'pc50_same_input' / 'clean_rotating'
HEALTHBENCH_REFERENCE = ROOT / 'healthbench' / 'result_test500'
BASELINES = {'R': 'r_learner', 'DR': 'dr_learner'}


def load_data(dataset, path, settings):
    if dataset == 'healthbench':
        if path is None:
            raise ValueError('--data must point to the original HealthBench 1_PC50_varstd.csv')
        if hashlib.sha256(path.read_bytes()).hexdigest() != settings['data_sha256']:
            raise ValueError('HealthBench CSV differs from the file used for the archived baselines')
        table = pd.read_csv(path)
        columns = [f'embd.PC{index}' for index in range(1,51)]
        return table[columns].to_numpy(float), table.GL.to_numpy(float), table.PL.to_numpy(float)

    labels = pd.read_csv(PRBENCH_DATA / 'PRBench_602_PC50_varstd.csv', usecols=['task','PL'])
    raw_gl = pd.read_csv(PRBENCH_DATA / 'labels_summary_602.csv', usecols=['task','gl'])
    gl = raw_gl.set_index('task', verify_integrity=True).loc[labels.task,'gl'].to_numpy(float)
    with np.load(PRBENCH_DATA / 'embeddings_gemini_001_768.npz') as archive:
        np.testing.assert_array_equal(archive['task'], labels.task)
        return archive['embeddings'].astype(float), gl, labels.PL.to_numpy(float)


def load_references(dataset, budgets):
    if dataset == 'healthbench':
        parts = [pd.read_csv(HEALTHBENCH_REFERENCE / f'{n}_reference_auc.csv') for n in budgets]
        metrics = pd.concat(parts, ignore_index=True)
    else:
        metrics = pd.read_csv(PRBENCH_REFERENCE / 'per_seed_auc.csv')
    baselines = metrics[metrics.method.isin(BASELINES)].pivot(
        index=['n','seed'], columns='method', values='auc').rename(columns=BASELINES)
    root = HEALTHBENCH_REFERENCE if dataset == 'healthbench' else PRBENCH_REFERENCE
    suffix = '_reference_predictions.csv.gz' if dataset == 'healthbench' else '_predictions.csv.gz'
    predictions = {n: pd.read_csv(root / f'{n}{suffix}', usecols=['seed','row',*BASELINES],
                                  float_precision='round_trip').set_index('seed') for n in budgets}
    return baselines, predictions


def compare(dataset, data_path, seed_subset, *, adaptive_gl=False, all_seeds=False):
    with (HERE / 'settings.json').open() as handle:
        settings = json.load(handle)[dataset]
    x, gl, pb = load_data(dataset, data_path, settings)
    budgets = sorted(map(int, settings['configs']))
    baselines, archived_predictions = load_references(dataset, budgets)
    allowed_seeds = list(range(42, 242)) if all_seeds else settings['seeds']
    seeds = allowed_seeds if seed_subset is None else seed_subset
    if not set(seeds).issubset(allowed_seeds) or len(seeds) != len(set(seeds)):
        raise ValueError('Choose distinct seeds from the documented evaluation set')
    adaptations = {}
    if adaptive_gl and dataset == 'prbench':
        with (HERE / 'adaptive_gl_settings.json').open() as handle:
            adaptations = json.load(handle)
    records = []
    for seed in seeds:
        test, pool = np.split(np.random.RandomState(seed).permutation(len(gl)), [settings['test_size']])
        pcs = x if dataset == 'healthbench' else PCA(50, svd_solver='full').fit(x[pool]).transform(x)
        for n in budgets:
            gs, pref = np.split(pool, [n])
            gold = gl[gs]
            if dataset == 'prbench':
                gold = gold * (pb[pref].std() / gold.std())
            inputs = pcs[gs], gold, pcs[pref], pb[pref]
            config = settings['configs'][str(n)]
            if str(n) in adaptations:
                model = AdaptivePC50Router().fit(*inputs, config=config, seed=seed,
                                                 adaptation=adaptations[str(n)])
                prior_slope = model.slope_
            else:
                model = HealthBenchKernelRouter().fit(*inputs, config=config, seed=seed)
                prior_slope = config['prior_slope']
            predicted = model.predict(pcs[test])
            archive = archived_predictions[n].loc[seed]
            np.testing.assert_array_equal(archive.row, test)
            reference = {name: auc(gl[test], archive[key].to_numpy(), seed)
                         for key, name in BASELINES.items()}
            for name, value in reference.items():
                np.testing.assert_allclose(value, baselines.loc[(n,seed), name], atol=1e-12, rtol=0)
            records.append(dict(n=n, seed=seed, standalone=auc(gl[test], predicted, seed),
                                prior_slope=prior_slope, **reference))
    return pd.DataFrame(records).sort_values(['n','seed'], ignore_index=True)


def summarize(data):
    output = data.groupby('n')[['standalone','r_learner','dr_learner']].mean()
    output['runs'] = data.groupby('n').size()
    output['gain_vs_r'] = output.standalone - output.r_learner
    output['gain_vs_dr'] = output.standalone - output.dr_learner
    return output.reset_index()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['healthbench','prbench'])
    parser.add_argument('--data', type=Path)
    parser.add_argument('--seed', type=int, action='append')
    parser.add_argument('--all-seeds', action='store_true', help='Use the matched 200 seeds, 42 through 241')
    parser.add_argument('--adaptive-gl', action='store_true', help='Enable the frozen PRBench adaptation')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    per_seed = compare(args.dataset, args.data, args.seed,
                       adaptive_gl=args.adaptive_gl, all_seeds=args.all_seeds)
    args.output.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(args.output / 'per_seed_auc.csv', index=False)
    summary = summarize(per_seed)
    summary.to_csv(args.output / 'summary.csv', index=False)
    print(summary.round(6).to_string(index=False))
