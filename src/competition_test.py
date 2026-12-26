"""S320. Read all blind forecasts, then use PURSUE answers only for scoring."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
from single_display import ROOT,VIS
from single_test import ground,target
from orient_fit import sample

def run(base):
    d=base/'s320';dst=ROOT/'results/S320';dst.mkdir(exist_ok=True)
    assert all((d/f'{tag}-forecast.npz').is_file()for tag in ('all','equal'))
    sessions=sample(base,VIS)
    truth=ground(base,VIS)
    rows=[];log=[];comp=[]
    for tag in ['all','equal']:
        a=pd.read_csv(d/f'{tag}-fit.csv')
        with np.load(d/f'{tag}-forecast.npz',allow_pickle=False)as z:
            t=np.stack([target(sessions[k],truth[k][1])for k in z['people']])
            assert len(t)==264
            hit=z['joint']==t[None,:,None,:]
            single=z['separate']==t[None,:,None,:]
            a['accuracy']=hit[0].mean((0,2))
            a['reverse']=hit[1].mean((0,2))
            a['joint']=hit[0].all(-1).mean(0)
            a['single']=single[0].mean((0,2))
            np.savez_compressed(d/f'{tag}-scores.npz',accuracy=hit[0].mean(-1),single=single[0].mean(-1))
        a.to_csv(d/f'{tag}-test.csv',index=False)
        f=pd.read_csv(d/f'{tag}-em.csv')
        for k,w in f.groupby('initialization'):
            log.append(dict(inputs=tag,initialization=k,n=len(w),converged=w.converged.sum(),
                            min=w.loglike.min(),median=w.loglike.median(),max_iter=w.iterations.max()))
        for k,z in a.groupby('method'):
            h=z[z.assay=='random']
            assert len(h)==128
            rows.append(dict(inputs=tag,method=k,primary=z.loc[z.assay=='primary','accuracy'].item(),
                 exchange=z.loc[z.assay=='exchange','accuracy'].item(),mean=h.accuracy.mean(),median=h.accuracy.median(),
                 minimum=h.accuracy.min(),q10=h.accuracy.quantile(.1),maximum=h.accuracy.max(),
                 independent=h.single.mean(),joint=h.joint.mean(),reverse=h.reverse.mean()))
        p=a[a.assay=='random'].pivot(index='sample',columns='method',values='accuracy')
        for key in ['different','em_different']:
            for h in p:
                if key==h:continue
                v=p[key]-p[h]
                comp.append(dict(inputs=tag,method=key,reference=h,delta=v.mean(),median=v.median(),
                         positive=(v>0).sum(),negative=(v<0).sum(),tied=(v==0).sum()))
    out=pd.DataFrame(rows)
    print(out[['inputs','method','primary','exchange','mean','median','minimum','q10','independent']].round(4).to_string(index=False))
    out.to_csv(dst/'scores.csv',index=False)
    pd.DataFrame(comp).to_csv(dst/'paired.csv',index=False)
    pd.DataFrame(log).to_csv(dst/'convergence.csv',index=False)
    # Prior scores must match, without relying on any particular file ordering.
    ref=pd.read_csv(ROOT/'results/S319/splits.csv')
    for s,t in [('mean','within_mean'),('different','within_cross')]:
        a=out[(out.inputs=='all')&(out.method==s)]['mean'].item()
        b=ref[(ref.assay=='random')&(ref.method==t)]['mean'].item()
        np.testing.assert_allclose(a,b,atol=1e-11)
if __name__=='__main__':run(Path(sys.argv[1]))
