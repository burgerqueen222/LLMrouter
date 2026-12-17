"""Train/evaluate using PC1..PC50. No text, topic or other task features are loaded."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DATA=ROOT/'dataset/PRBench_602_v1/data 2'
from router import SameInputRouter
from reference import auc,strict_inputs,strict_split,old_predictions,rbf


def run(mode):
    table=pd.read_csv(DATA/'PRBench_602_PC50_varstd.csv')
    ids=table.task.to_numpy()
    x=table[[f'embd.PC{i}' for i in range(1,51)]].to_numpy(float)
    gl=table.GL.to_numpy(float)
    pl=table.PL.to_numpy(float)
    y=pd.read_csv(DATA/'labels_summary_602.csv',usecols=['task','gl']).set_index('task').loc[ids,'gl'].to_numpy()
    if mode!='historical':
        embeddings=np.load(DATA/'embeddings_gemini_001_768.npz')
        np.testing.assert_array_equal(embeddings['task'],ids)
        raw=embeddings['embeddings'].astype(float)
        if mode=='holdout':
            x,fixed_test,fixed_pool=strict_inputs(raw)
    if mode!='historical':
        _,fit_pb,ref=rbf.load_reference()
    out=HERE/mode
    out.mkdir(exist_ok=True)
    budgets=(50,100,150)
    if mode=='holdout':
        base={n:pd.read_csv(HERE/'holdout_baselines'/f'{n}.csv.gz',
                            float_precision='round_trip').set_index('seed') for n in budgets if (HERE/'holdout_baselines'/f'{n}.csv.gz').exists()}
    if mode=='historical':
        previous={n:pd.read_csv(HERE/'previous_slope_baselines'/f'{n}.csv.gz',
                                float_precision='round_trip').set_index('seed') for n in budgets}
    metrics=[]
    records={n:[] for n in budgets}
    for seed in range(42,242):
        if mode=='holdout':
            test,pool=fixed_test,fixed_pool
        else:
            test,pool=np.split(np.random.RandomState(seed).permutation(len(gl)),[121])
        if mode=='clean_rotating':
            x=PCA(50,svd_solver='full').fit(raw[pool]).transform(raw)
        for n in budgets:
            gs,pref=strict_split(pool,n,seed) if mode=='holdout' else np.split(pool,[n])
            assert len(test)==121 and len(gs)==n and np.unique(np.r_[test,gs,pref]).size==len(gl)
            if mode!='holdout':
                with np.load(ROOT/'results'/f'{n}G_seed{seed}_split.npz') as split:
                    for name,ix in [('gs',gs),('pb',pref),('test',test)]:
                        np.testing.assert_array_equal(split[name+'_csv_rows'],ix+2)
            if mode=='historical':
                pred=pd.read_csv(ROOT/'results'/f'{n}G_seed{seed}_test_predictions.csv',float_precision='round_trip')
                prev=previous[n].loc[seed]
                for df in (pred,prev):
                    np.testing.assert_array_equal(df.csv_row,test+2)
                scores={'fixed':pred.fused_prediction.to_numpy(),'previous_slope':prev.fused_prediction.to_numpy(),
                        'R':pred.rlearner_prediction.to_numpy(),'DR':pred.drlearner_prediction.to_numpy()}
                target=gl[gs]
            else:
                target=y[gs]*(pl[pref].std()/y[gs].std())
                if mode=='holdout' and n in base:
                    history=base[n].loc[seed]
                    np.testing.assert_array_equal(history.row,test)
                    scores={m:history[m].to_numpy() for m in ('fixed','R','DR')}
                else:
                    scores=old_predictions(x,gs,pref,test,y[gs],pl[pref],seed,fit_pb,ref)
            for name,all50,pb_effect in [('new_50pc',True,'varying'),('constant_pb',True,'constant'),
                                         ('gold_only',True,'off'),('leading_pc',False,'varying')]:
                model=SameInputRouter(all50,pb_effect).fit(x[gs],target,x[pref],pl[pref])
                scores[name]=model.predict(x[test])
            metrics.extend((n,seed,name,auc(y[test],score,seed)) for name,score in scores.items())
            records[n].append(pd.DataFrame(dict(seed=seed,task=ids[test],row=test,raw_gl=y[test],**scores)))
        if (seed-41)%25==0: print(mode,seed-41,flush=True)
    for n,frames in records.items():
        pd.concat(frames).to_csv(out/f'{n}_predictions.csv.gz',index=False)
    df=pd.DataFrame(metrics,columns=['n','seed','method','auc'])
    df.to_csv(out/'per_seed_auc.csv',index=False)
    avg=df.groupby(['n','method']).auc.mean().unstack()
    avg.to_csv(out/'summary.csv')
    paired=df.pivot(index=['n','seed'],columns='method',values='auc')
    rows=[]
    for n in budgets:
        for method in paired:
            delta=paired.loc[n,'new_50pc']-paired.loc[n,method]
            rows.append((n,method,delta.mean(),(delta>0).sum(),len(delta)))
    pd.DataFrame(rows,columns=['n','comparator','mean_difference','wins','rounds']).to_csv(out/'paired.csv',index=False)
    manifest=dict(mode=mode,seeds=[42,241],test_size=121,budgets=budgets,input_columns=list(table.columns[1:51]),
                  model_hash=hashlib.sha256((HERE/'router.py').read_bytes()).hexdigest(),unit='raw GL AUC vs shared Random')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(avg.to_string())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['historical','clean_rotating','holdout'])
    run(parser.parse_args().mode)
