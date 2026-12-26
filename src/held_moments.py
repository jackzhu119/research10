"""S313. Held-array tests of corrected quartics and full third-order averages."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
from math import comb
from stats_common import describe,holm
from spectral_bridge import center
from complete_moment import average,grams
from null_variance import lifts,score
from measure_geometry import seed
from measure_source import BASE,ROOT

def increasing(x,y,order):
    """Third moment on a single order as a strict-upper triangular cycle.

    Kong and Valiant's ordered-path construction with disjoint paired
    differences as in Pospisil and Pillow. Use total, not per feature.
    """
    n=len(x)//2
    a=order[:2*n:2];b=order[1:2*n:2]
    h=.5*((x[a]-x[b])@(y[a]-y[b]).T)
    t=np.triu(h,1)
    return np.einsum('ij,ji->',t@t,h)/comb(n,3)
def panel(x,y):
    n=len(x)
    G=grams((3,),x,y,'symmetric')
    D=lifts(G[0,1],G[0,0],G[1,1])
    a={}
    ans=dict(power=score(D,n,'power',0),power_adjusted=score(D,n,'power'),
          area=score(D,n,'area',0),area_adjusted=score(D,n,'area'),
          third=average(G,(3,),'directed',a),third_adjusted=average(G,(3,),'symmetric',a),
          scale=(np.trace(G[0,0])+np.trace(G[1,1]))/(2*n))
    return ans
def half(x,j,view,stage,output):
    if stage=='swapped':x=np.roll(x,40,axis=0)
    assert x.shape==(80,200,17)
    h=panel(x[40:60].mean(0),x[60:].mean(0))
    rg=np.random.default_rng(seed('things',j,'higher-'+view+'-'+stage))
    n=x.shape[1]
    logs=[];orders=[]
    for i in range(20):
        a,b=x[i],x[i+20]
        z=panel(a,b)
        v=np.array([increasing(a,b,rg.permutation(n))for _ in range(32)])
        orders.append(v)
        row=dict(index=i,**z)
        for name in ['power','area','third']:
            t=h[name]
            row['ref_'+name]=t
            row[name+'_old_loss']=(z[name]-t)**2
            row[name+'_new_loss']=(z[name+'_adjusted']-t)**2
        row['one_loss']=np.mean((v-h['third'])**2)
        row['many_loss']=(v.mean()-h['third'])**2
        row['ordered_loss']=(increasing(a,b,np.arange(n))-h['third'])**2
        row['scatter']=v.std(ddof=1)
        logs.append(row)
    np.save(output/f'{view}-{stage}.npy',np.stack(orders),allow_pickle=False)
    a=pd.DataFrame(logs)
    a.to_csv(output/f'{view}-{stage}.csv',index=False)
    d=dict(view=view,stage=stage,number=j,**a.drop(columns='index').mean().to_dict())
    for key in ['power','area','third','one','many','ordered']:
        quartic=key in ['power','area']
        if key in ('power','area','third'):
            old=d[key+'_old_loss'];new=d[key+'_new_loss']
        else:
            old=d[key+'_loss'];new=d['third_old_loss']
        den=d['scale']**(4 if quartic else 6)
        d[key+'_before']=old/den;d[key+'_after']=new/den
        d[key+'_gain']=(old-new)/den
        d[key+'_fraction']=1-new/old if old>0 else np.nan
    return d
def subject(j):
    path=BASE/f's308-things-{j:02}'
    if not path.joinpath('summary.csv').is_file():raise ValueError('missing inputs')
    out=BASE/f's313-things-{j:02}';out.mkdir(exist_ok=True)
    results=[]
    with np.load(path/'features.npz',allow_pickle=False)as s:
        for name in ['post','pre']:
            v=np.asarray(s[name],float)/np.sqrt(17)
            assert np.isfinite(v).all()
            for task in ['first','swapped']:results.append(half(v,j,name,task,out))
    pd.DataFrame(results).to_csv(out/'summary.csv',index=False)
    print(j,'complete',flush=True)
def collect():
    d=ROOT/'results/S313';d.mkdir(exist_ok=True)
    z=pd.concat([pd.read_csv(BASE/f's313-things-{j:02}/summary.csv')for j in range(10)],ignore_index=True)
    assert len(z)==40 and not z.duplicated(['view','stage','number']).any()
    assert np.isfinite(z.select_dtypes('number').values).all()
    out=[];tests=[]
    for (v,s),u in z.groupby(['view','stage']):
        for t in ('power','area','third','one','many','ordered'):
            b=u[t+'_before'].mean();a=u[t+'_after'].mean()
            desc=describe(u[t+'_gain'])
            out.append(dict(view=v,stage=s,contrast=t,before=b,after=a,
                  relative=1-a/b if b else np.nan,
                  median_fraction=u[t+'_fraction'].median(),
                  n=len(u),positive=desc['positive'],negative=desc['negative'],
                  mean=desc['estimate'],sd=desc['sd']))
            if v=='post'and s=='first'and t in ('power','area','third','one'):
                tests.append(dict(contrast=t,**desc))
    a=pd.DataFrame(out)
    a.to_csv(d/'risk.csv',index=False)
    test=pd.DataFrame(tests)
    test['holm_sign_p']=holm(test.sign_p)
    test.to_csv(d/'tests.csv',index=False)
    print(a[['view','stage','contrast','relative','median_fraction','positive','negative']].round(5).to_string(index=False))
    print(test[['contrast','positive','negative','holm_sign_p']].to_string(index=False))
if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    elif sys.argv[1]=='all':
        for j in range(10):subject(j)
        collect()
    else:subject(int(sys.argv[1]))

