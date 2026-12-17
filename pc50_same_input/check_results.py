"""Independently recompute every AUC, plot curves, bootstrap fixed-test task differences."""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from run import HERE,DATA,ROOT
from reference import RATIOS,fixed_quota_curve

METHODS=('fixed','R','DR','new_50pc')
COLORS=('#818181','#4583b3','#348764','#b55222')
NAMES=('Original Fused','R-learner','DR-learner','New 50-PC router')


def verify(mode):
    out=HERE/mode
    scores=pd.read_csv(out/'per_seed_auc.csv').pivot(index=['n','seed'],columns='method',values='auc')
    ref=pd.read_csv(DATA/'labels_summary_602.csv',usecols=['task','gl']).set_index('task').gl
    summary=pd.read_csv(out/'summary.csv').set_index('n')
    np.testing.assert_allclose(summary[scores.columns],scores.groupby(level='n').mean(),atol=1e-12)
    weights=np.trapezoid(np.clip(RATIOS[:,None]*121-np.arange(121),0.,1.),RATIOS,axis=0)/121
    wt=np.r_[0.,weights.cumsum()]
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
    ci=[]
    for ax,n in zip(axes,(50,100,150)):
        data=pd.read_csv(out/f'{n}_predictions.csv.gz',float_precision='round_trip')
        assert len(data)==200*121 and set(data.seed)==set(range(42,242))
        counts=np.random.default_rng(3301).multinomial(121,np.ones(121)/121,size=500)
        task_deltas=np.zeros(500)
        curves={m:np.zeros(61) for m in METHODS}
        for seed,group in data.groupby('seed'):
            y=group.raw_gl.to_numpy()
            np.testing.assert_array_equal(y,ref.loc[group.task])
            random=np.random.default_rng(seed+1000003).random(121)
            random_curve=fixed_quota_curve(y,random)
            if mode=='holdout':
                if seed==42: ids=group.task.to_numpy()
                np.testing.assert_array_equal(group.task,ids)
            for m in scores.columns:
                s=group[m].to_numpy()
                order=np.argsort(-s)
                actual=weights@(y[order]-y[np.argsort(-random)])
                np.testing.assert_allclose(actual,scores.loc[(n,seed),m],atol=1e-12,rtol=0)
                if m in METHODS: curves[m]+=fixed_quota_curve(y,s)-random_curve
                if mode=='holdout' and m in ('fixed','new_50pc'):
                    end=counts[:,order].cumsum(axis=1)
                    boot=(wt[end]-wt[end-counts[:,order]])@y[order]
                    task_deltas+=(1 if m=='new_50pc' else -1)*boot
        if mode=='holdout': ci.append((n,*np.quantile(task_deltas/200,[.025,.975])))
        for m,c,label in zip(METHODS,COLORS,NAMES):
            ax.plot(RATIOS,curves[m]/200,color=c,label=label)
        ax.axhline(0,color='grey',ls=':',lw=.8)
        ax.set(title=f'GS = {n}',xlabel='Primary model usage ratio')
    axes[0].set_ylabel('Mean raw GL gain per test row')
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/'gain_curves.png',dpi=180)
    plt.close(fig)
    if ci: pd.DataFrame(ci,columns=['n','low_95','high_95']).to_csv(out/'paired_task_bootstrap.csv',index=False)
    development_scores=ROOT/'small_data_optimization/rotating/per_seed_auc.csv'
    if mode=='historical' and development_scores.is_file():
        earlier=pd.read_csv(development_scores)
        earlier=earlier[earlier.method=='pc'].set_index(['n','seed']).sort_index()
        np.testing.assert_allclose(earlier.auc,scores.leading_pc,atol=1e-12,rtol=0)
    print(mode,'verified 600 splits, all AUCs')


if __name__=='__main__':
    for mode in sys.argv[1:] or ['historical','clean_rotating','holdout']:
        verify(mode)
