"""S319. Score frozen predictions; this stage may read outcomes."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from single_test import trained,target,ground
from orient_fit import sample
from single_display import VIS,ROOT

def load(base,d):
    with np.load(d/'forecasts.npz',allow_pickle=False)as s:r={k:s[k]for k in s}
    z=pd.read_csv(d/'fit.csv')
    with np.load(d/'lines.npz',allow_pickle=False)as s:v=s['directions']
    assert z.shape[0]==r['joint'].shape[2]==v.shape[1]==750
    assert np.max(r['ties'])==1
    raw=sample(base,VIS)
    labels=ground(base,VIS)
    expected=np.stack([target(raw[k],labels[k][1])for k in r['test']])
    correct=np.eye(5)[expected]
    acc=np.einsum('tmnbc,mbc->tmn',r['joint'],correct)/5
    single=np.einsum('tmnbc,mbc->tmn',r['single'],correct)/5
    exact=np.all(r['permutations'][r['choice']]==expected[None,:,None,:],axis=-1)
    z['accuracy']=acc[0].mean(0)
    z['single']=single[0].mean(0)
    z['reverse']=acc[1].mean(0)
    z['joint']=exact[0].mean(0)
    z['anatomical_accuracy']=np.where(z.against_anchor.values>0,z.accuracy,z.reverse)
    np.savez_compressed(d/'scores.npz',acc=acc,single=single,joint=exact)
    u=trained(base)[0]['supervised']
    with np.load(base/'s288fits/source.npz')as x:C=x['covariance']
    z['cosine']=(u@C@v)/np.sqrt((u@C@u)*np.sum(v*(C@v),0))
    assert np.isfinite(z.cosine).all()
    z['abs_cosine']=np.abs(z.cosine)
    for tag,ref in [('primary',.28181818181818),('exchange',.9060606060606)]:
        np.testing.assert_allclose(z.loc[(z.assay==tag)&(z.method=='within_mean'),'accuracy'],ref,atol=1e-12)
    z.to_csv(d/'outcomes.csv',index=False)
    return z
def summarize(z,dst):
    primary=z[z.assay.isin(['primary','exchange'])]
    cols=['assay','method','accuracy','joint','single','reverse','anatomical_accuracy','cosine','largest','agreement','eigen1','eigen2']
    primary[cols].to_csv(dst/'original.csv',index=False)
    print(primary[cols].round(4).to_string(index=False),flush=True)
    a=[];b=[]
    for tag in ('leave','random'):
        s=z[z.assay==tag]
        w=s.pivot(index='sample',columns='method',values='accuracy')
        for name,f in s.groupby('method'):
            a.append(dict(assay=tag,method=name,observations=len(f),
                mean=f.accuracy.mean(),median=f.accuracy.median(),minimum=f.accuracy.min(),
                q10=f.accuracy.quantile(.1),maximum=f.accuracy.max(),cosine=f.cosine.mean(),
                unsigned=f.abs_cosine.mean(),agreement=f.agreement.mean(),single=f.single.mean(),
                reverse=f.reverse.mean(),anatomy=f.anatomical_accuracy.mean(),
                anchor_disagree=(f.against_anchor<0).sum(),largest=f.largest.mean()))
        for x,y in [('within_cross','within_mean'),('total_cross','total_mean'),
                    ('total_mean','within_mean'),('total_cross','within_cross'),('total_cross','total_full')]:
            v=w[x]-w[y]
            b.append(dict(assay=tag,method=x,comparator=y,mean=v.mean(),median=v.median(),
                          larger=(v>1e-12).sum(),smaller=(v< -1e-12).sum(),same=(np.abs(v)<=1e-12).sum()))
    u=pd.DataFrame(a)
    u.to_csv(dst/'splits.csv',index=False)
    pd.DataFrame(b).to_csv(dst/'paired.csv',index=False)
    print(u[['assay','method','mean','median','minimum','q10','maximum','single','anatomy','largest']].round(4).to_string(index=False))
    print(pd.DataFrame(b).query("assay=='random'").round(5).to_string(index=False))
    f=z[z.assay=='leave']
    f.groupby('method').apply(lambda x:pd.Series(dict(mean=x.accuracy.mean(),best=x.accuracy.max(),
           next_best=x.accuracy.nlargest(2).min(),low=x.accuracy.min(),best_cos=x.cosine.max())),include_groups=False).to_csv(dst/'influence.csv')
def run(base):
    d=base/'s319'
    dst=ROOT/'results/S319';dst.mkdir(exist_ok=True)
    z=load(base,d)
    summarize(z,dst)
if __name__=='__main__':run(Path(sys.argv[1]))

