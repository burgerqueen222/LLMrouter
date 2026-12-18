"""Select one PB prior slope per dataset and GS budget by development routing AUC."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from standalone_pc50.adaptive_gl import kernel_candidates, loo_options, pb_scores, search_space
from standalone_pc50.compare_adaptive_gl import DEV as PR_DEV
from standalone_pc50.evaluate import HERE, auc, load_data
from standalone_pc50.model import HealthBenchKernelRouter, gl_kernel

SEEDS = tuple(range(42, 242))
# Original frozen HealthBench development splits, excluding the 152 review splits.
HEALTH_DEV = (42, 44, 49, 54, 58, 63, 71, 77, 84, 91, 101, 106,
              112, 120, 132, 139, 148, 157, 168, 176, 187, 201, 218, 233)
SLOPES = (0., .35, 1., 2., 3., 4., 6., 8., 10., 12., 16., 24., 32.)


def adaptive_heads(semantic, interaction, gold, centered, mode):
    """Choose strength and penalty separately for each fixed slope."""
    strengths, penalties, _ = search_space(mode, 'none', 0.)
    best = {}
    for strength in strengths:
        kernel = semantic + strength * interaction
        for error, penalty, slope in loo_options(kernel, gold, centered, penalties, SLOPES):
            if slope not in best or error < best[slope][0]:
                best[slope] = (error, strength, penalty)
    return {slope: (strength, penalty) for slope, (_, strength, penalty) in best.items()}


def sweep(dataset, data_path):
    pr = dataset == 'prbench'
    settings = json.loads((HERE / 'settings.json').read_text())[dataset]
    adaptations = json.loads((HERE / 'adaptive_gl_settings.json').read_text())
    holdout = set(SEEDS) - set(PR_DEV) if pr else set(settings['seeds'])
    development = set(PR_DEV if pr else HEALTH_DEV)
    assert development.isdisjoint(holdout)
    configs = settings['configs']
    designs = {adaptations[key][0] if pr else cfg['design'] for key, cfg in configs.items()}
    x, gl, pl = load_data(dataset, data_path, settings)
    router = HealthBenchKernelRouter()
    rows = []
    archived = pd.read_csv(HERE / 'adaptive_results' / f'{dataset}_per_seed.csv')
    reference = archived.set_index(['n', 'seed']).standalone_adaptive
    for seed in SEEDS:
        test, train = np.split(np.random.RandomState(seed).permutation(len(gl)), [settings['test_size']])
        pcs = PCA(50, svd_solver='full').fit(x[train]).transform(x) if pr else x
        features = kernel_candidates(pcs, train, seed, designs)
        split = 'development' if seed in development else 'holdout' if seed in holdout else 'other'
        for key, cfg in configs.items():
            n = int(key)
            gs, pref = np.split(train, [n])
            design, encoding, alpha, mode = (
                adaptations[key][:4] if pr else (cfg['design'], cfg['label_encoding'], cfg['pb_penalty'], 'raw')
            )
            basis = features[design]
            query = np.r_[gs, test]
            pb = pb_scores(basis, pref, query, pl[pref], alpha, encoding)
            d = pb - pb[:n].mean()
            z = d / max(d[:n].std(), 1e-8) if mode == 'standardized' else d
            gold = gl[gs] * (pl[pref].std() / gl[gs].std()) if pr else gl[gs]
            if pr:
                semantic = basis[query] @ basis[gs].T
                interaction = np.outer(z, z[:n]) * (1. + semantic)
                heads = adaptive_heads(semantic[:n], interaction[:n], gold, d[:n], mode)
                scores = {slope: router.route(semantic + strength * interaction, d, gold, slope, penalty)
                          for slope, (strength, penalty) in heads.items()}
            else:
                kernel = gl_kernel(basis[query], basis[gs], d, d[:n], cfg['interaction'])
                base = router.route(kernel, d, gold, 0., cfg['gl_penalty'])
                prior_response = router.route(kernel, d, np.zeros_like(gold), 1., cfg['gl_penalty'])
                scores = {slope: base + slope * prior_response for slope in SLOPES}
                heads = dict.fromkeys(SLOPES, (cfg['interaction'], cfg['gl_penalty']))
            for slope, score in scores.items():
                strength, penalty = heads[slope]
                rows.append((dataset, n, seed, split, slope, strength, penalty,
                             auc(gl[test], score, seed), reference.loc[n, seed]))
        if seed % 25 == 0:
            print(dataset, seed, flush=True)
    return pd.DataFrame(rows, columns=['dataset', 'n', 'seed', 'split', 'a0', 'interaction',
                                       'gl_penalty', 'auc', 'previous_auc'])


def summarize(rows):
    keys = ['dataset', 'n', 'a0']
    dev = rows[rows.split == 'development'].groupby(keys).auc.mean().rename('development_auc').reset_index()
    winners = dev.loc[dev.groupby(['dataset', 'n']).development_auc.idxmax()]
    review = rows[rows.split == 'holdout']
    records = []
    rng = np.random.default_rng(82139)
    for winner in winners.itertuples(index=False):
        subset = rows[(rows.dataset == winner.dataset) & (rows.n == winner.n)]
        confirmed = review[(review.dataset == winner.dataset) & (review.n == winner.n)]
        held = confirmed[confirmed.a0 == winner.a0].sort_values('seed')
        delta = (held.auc - held.previous_auc).to_numpy()
        delta[np.abs(delta) < 1e-12] = 0.
        boot = rng.choice(delta, size=(5000, len(delta))).mean(axis=1)
        low, high = np.quantile(boot, [.025, .975])
        scores = confirmed.groupby('a0').auc.mean()
        selected = subset[subset.a0 == winner.a0]
        records.append(dict(dataset=winner.dataset, n=winner.n, a0=winner.a0,
                            development_auc=winner.development_auc, holdout_rounds=len(held),
                            holdout_auc=held.auc.mean(), previous_holdout_auc=held.previous_auc.mean(),
                            holdout_gain=delta.mean(), ci_low=low, ci_high=high,
                            all_200_auc=selected.auc.mean(),
                            holdout_best_a0_descriptive=scores.idxmax(),
                            holdout_best_auc_descriptive=scores.max()))
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['healthbench', 'prbench'])
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = sweep(args.dataset, args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output / f'{args.dataset}_slope_per_seed.csv.gz', index=False)
    rows.groupby(['dataset', 'n', 'split', 'a0']).auc.agg(['size', 'mean']).to_csv(
        args.output / f'{args.dataset}_slope_grid.csv')
    report = summarize(rows)
    report.to_csv(args.output / f'{args.dataset}_slope_selected.csv', index=False)
    print(report.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
