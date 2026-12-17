"""Pair both methods on identical numerical PC and predicted-PB inputs."""
import numpy as np
import pandas as pd
from run import ROOT, HERE, DATA
from router import SameInputRouter
from reference import rbf, rbf_weight, fixed_calibration, auc


def run():
    table=pd.read_csv(DATA/'PRBench_602_PC50_varstd.csv')
    x=table[[f'embd.PC{i}' for i in range(1,51)]].to_numpy(float)
    gl,pl=table.GL.to_numpy(),table.PL.to_numpy()
    y=pd.read_csv(DATA/'labels_summary_602.csv',usecols=['task','gl']).set_index('task').loc[table.task,'gl'].to_numpy()
    _,fit_pb,_=rbf.load_reference()
    out=HERE/'shared_pb'
    out.mkdir(exist_ok=True)
    results=[]
    for n in (50,100,150):
        predictions=[]
        for seed in range(42,242):
            with np.load(ROOT/'results'/f'{n}G_seed{seed}_split.npz') as split:
                test,gs,pref=(split[k+'_csv_rows']-2 for k in ('test','gs','pb'))
            pb_model,_=fit_pb(x[pref],pl[pref],seed=seed)
            pgs,pp,pt=(pb_model.predict(x[i]) for i in (gs,pref,test))
            # Both routes below share this one fitted Extra Trees instance and its predictions.
            upper_inputs=np.c_[x[gs],pgs]
            delta=rbf.fit_tuned_residual(upper_inputs,gl[gs]-pgs,n,len(x),len(test))
            pseudo=pp+delta.predict(np.c_[x[pref],pp])
            lower=rbf.final_rf(np.vstack((x[gs],x[pref])),np.r_[gl[gs],pseudo])
            upper,_=fixed_calibration.fit_improved(upper_inputs,gl[gs],seed)
            w=rbf_weight(n)
            old=w*lower.predict(x[test])+(1-w)*upper.predict(np.c_[x[test],pt])

            router=SameInputRouter()
            router.gs_pb_=pgs-pgs.mean()
            target=gl[gs]
            if n<=50: target=.5*target+.5*np.clip(target,*np.quantile(target,[.05,.95]))
            kernel=router.gold_kernel(router.similarity(x[gs],x[gs]),router.gs_pb_)
            bias,coef=router.ridge(kernel,target,.5)
            kernel=router.gold_kernel(router.similarity(x[test],x[gs]),pt-pgs.mean())
            new=bias+kernel@coef
            predictions.append(pd.DataFrame(dict(seed=seed,task=table.task.to_numpy()[test],row=test,
                                                raw_gl=y[test],predicted_pb=pt,fixed=old,new_shared_pb=new)))
            results.append((n,seed,auc(y[test],old,seed),auc(y[test],new,seed)))
        pd.concat(predictions).to_csv(out/f'{n}_predictions.csv.gz',index=False)
        print(n,flush=True)
    d=pd.DataFrame(results,columns=['n','seed','fixed','new_shared_pb'])
    d['difference']=d.new_shared_pb-d.fixed
    d.to_csv(out/'per_seed_auc.csv',index=False)
    summary=d.groupby('n')[['fixed','new_shared_pb','difference']].mean()
    summary['wins']=d.assign(win=d.difference>0).groupby('n').win.sum()
    summary.to_csv(out/'summary.csv')
    print(summary)

if __name__=='__main__':
    run()
