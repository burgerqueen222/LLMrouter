"""Select the PC50 adaptation on PRBench development splits, then verify frozen settings."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from standalone_pc50.adaptive_gl import fit_gl, kernel_candidates, pb_scores, search_space
from standalone_pc50.evaluate import HERE, auc, load_data
from standalone_pc50.model import HealthBenchKernelRouter

ROOT = HERE.parent
BASE = ROOT.parent / 'HealthBench_pc50' / 'standalone_seeds_42_241'
OUTPUT = ROOT.parent / 'HealthBench_pc50' / 'adaptive_gl_comparison'
HEALTH_CSV = BASE.parent / 'dataset' / '1_PC50_varstd.csv'
SEEDS = tuple(range(42,242))
DEV = tuple(np.random.default_rng(21218).choice(SEEDS, 48, replace=False).tolist())
HOLDOUT = tuple(seed for seed in SEEDS if seed not in DEV)
PROTOCOL = json.loads((HERE/'settings.json').read_text())


def grid():
    candidates = []
    for design in ('raw','median15','median30','median50'):
        for encoding in (0,1):
            for pb_alpha in (2.,8.,20.):
                for target_mode in ('standardized','raw'):
                    for slope_rule in ('none','select','fixed'):
                        candidates.append([design,encoding,pb_alpha,target_mode,slope_rule])
    return candidates


def candidate(basis, gs, pref, test, gold, pl, config, options):
    _, encoding, alpha, mode, slope_rule = options
    predicted_pb = pb_scores(basis, pref, np.r_[gs,test], pl[pref], alpha, encoding)
    return fit_gl(basis, gs, test, gold, predicted_pb, mode,
                  *search_space(mode, slope_rule, config['prior_slope']))


def run(stage, shard, shards):
    dataset = 'healthbench' if stage == 'healthbench' else 'prbench'
    protocol = PROTOCOL[dataset]
    x, gl, pl = load_data(dataset, HEALTH_CSV, protocol)
    saved = pd.read_csv(BASE/dataset/'per_seed_auc.csv').set_index(['n','seed']).standalone
    if stage == 'dev':
        seeds = DEV
        configs = grid()
    elif stage == 'verify':
        seeds = HOLDOUT
        selected = json.loads((OUTPUT/'selected.json').read_text())
        configs = list(selected.values())
    else:
        seeds = SEEDS
        configs = []
    designs = sorted({cfg[0] for cfg in configs})
    for seed in seeds[shard::shards]:
        destination = OUTPUT/f'{stage}_{seed}.csv'
        if destination.exists():
            continue
        test, pool = np.split(np.random.RandomState(seed).permutation(len(gl)), [protocol['test_size']])
        pcs = x if dataset=='healthbench' else PCA(50, svd_solver='full').fit(x[pool]).transform(x)
        bases = kernel_candidates(pcs, pool, seed, designs)
        records = []
        for key, config in protocol['configs'].items():
            n = int(key)
            gs,pref = np.split(pool,[n])
            gold = gl[gs]
            if dataset=='prbench':
                gold = gold * pl[pref].std()/gold.std()
            original = float(saved.loc[n,seed])
            if stage=='healthbench':
                model = HealthBenchKernelRouter().fit(pcs[gs],gold,pcs[pref],pl[pref],config=config,seed=seed)
                area = auc(gl[test],model.predict(pcs[test]),seed)
                np.testing.assert_allclose(area,original,atol=1e-12,rtol=0)
                records.append(dict(n=n,seed=seed,config='original',original=original,adaptive=area))
                continue
            for options in (configs if stage=='dev' else [selected[key]]):
                scores, detail = candidate(bases[options[0]],gs,pref,test,gold,pl,config,options)
                area = auc(gl[test], scores, seed)
                records.append(dict(n=n,seed=seed,config=json.dumps(options),original=original,adaptive=area,**detail))
        temporary = destination.with_suffix('.tmp')
        pd.DataFrame(records).to_csv(temporary,index=False)
        temporary.replace(destination)
        print(stage,seed,flush=True)


def report(stage, seeds):
    data = pd.concat(pd.read_csv(OUTPUT/f'{stage}_{seed}.csv') for seed in seeds)
    data['gain'] = data.adaptive-data.original
    data['win'] = data.gain > 1e-12
    summary = data.groupby(['n','config']).agg(
        rounds=('seed','size'),original=('original','mean'),
        adaptive=('adaptive','mean'),gain=('gain','mean'),wins=('win','sum')).reset_index()
    assert summary.rounds.eq(len(seeds)).all()
    summary.to_csv(OUTPUT/f'{stage}_summary.csv',index=False)
    if stage == 'dev':
        best = summary.loc[summary.groupby('n').gain.idxmax()].set_index('n')
        selected = {int(n):json.loads(options) for n, options in best.config.items()}
        (OUTPUT/'selected.json').write_text(json.dumps(selected,indent=2)+'\n')
        print(best.to_string())
    else:
        data.sort_values(['n','seed']).to_csv(OUTPUT/f'{stage}_per_seed.csv',index=False)
        print(summary.to_string(index=False))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['dev','verify','healthbench'])
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--summary',action='store_true')
    args=parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    if args.summary:
        report(args.stage, {'dev':DEV,'verify':HOLDOUT,'healthbench':SEEDS}[args.stage])
    else:
        run(args.stage,args.shard,args.shards)
