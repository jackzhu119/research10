"""Graph-only ex ante contact risk vs the independent S557 randomization calculations."""
from math import comb
from itertools import product
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from random_rotations import predict
from simultaneous_design import OUT as INPUT,fingerprint
from pair_exclusion import overlap

OUT=BASE/'s560out'


def marginal(d,m,g):
    """Independent one-site calculation without the polynomial recurrence.

    Fix one held position i in rotation h. If it is a positive, hold that
    positive in h. If a rival, all positive rotations are chosen freely.
    For each possible count of other held positives by rotation, the
    training positions are uniformly sampled from sites other than i.
    No incident positive iff each rotation avoids every graph neighbor.
    """
    w=d*m;k=len(g)//w
    sample=np.arange(len(g))//w
    per=g.reshape(len(g),k,w).sum(2)
    table=np.stack([np.array([comb(w-z,y)/comb(w,y)for z in range(w+1)])for y in range(d+1)])
    local=np.stack([np.array([comb(w-1-z,y)/comb(w-1,y)for z in range(w)])for y in range(d+1)])
    out=[]
    for is_positive in (True,False):
        val=[]
        for r in product(range(k),repeat=d-int(is_positive)):
            counts=d-np.bincount(r,minlength=k)
            prob=table[counts[None,:],per]
            j=np.arange(len(g))
            prob[j,sample]=local[counts[sample]-int(is_positive),per[j,sample]]
            val.append(prob.prod(1).mean())
        out.append(1.-np.mean(val))
    return out


def run():
    result=[];designs={}
    for n in [555,556]:
        assert pd.read_csv(ROOT/f'results/S{n}/seal.csv').iloc[0].to_dict()==fingerprint(n)
        # Use only grouping labels, graph and code dimensions from inputs.
        v=pd.read_csv(INPUT[n]/'expected.csv',usecols=['file','part','study'])
        v=v[v.part=='held'][['study','file']].drop_duplicates()
        for tag,f in v.itertuples(index=False,name=None):
            d,m=(1,8)if n==555 else (2,6)
            with np.load(INPUT[n]/'inputs'/f'{f:03d}.npz')as z:g=z['whole']
            for i,graph in enumerate(g):
                key=(d,m,len(graph),np.packbits(graph).tobytes())
                if key not in designs:
                    pred=predict(d,m,graph)
                    a,b=marginal(d,m,graph)
                    err=max(abs(a-pred['pos']),abs(b-pred['neg']))
                    if err>1.e-9:raise ArithmeticError('marginal check')
                    designs[key]=dict(graph_id=len(designs),maxerr=err,**pred)
                k=len(graph)//(d*m)
                result.append(dict(study=tag,file=f,block=i,cycles=k,axes=d,options=m,**designs[key]))
    OUT.mkdir(exist_ok=True)
    data=pd.DataFrame(result)
    data.to_csv(OUT/'predictions.csv.gz',index=False)
    compact=data.groupby('study').agg(files=('file','nunique'),decisions=('block','size'),graphs=('graph_id','nunique'),
            qmin=('rate','min'),qmax=('rate','max'),mean=('rate','mean'),positive_contact=('pos','mean'),
            negative_contact=('neg','mean'),chance=('chance','mean'),error=('maxerr','max')).reset_index()
    compact['above']=data.assign(plus=lambda x:x.rate>x.chance).groupby('study').plus.sum().to_numpy()
    compact['auc']=.5+.5*(compact.negative_contact-compact.positive_contact)
    s=pd.concat([pd.read_csv(ROOT/f'results/S557/{tag}.csv')for tag in ['bnci','bciaut']])
    comp=s.query("design=='random_per_rotation'")[['study','rate']].rename(columns={'rate':'simulation'})
    compact=compact.merge(comp,on='study',validate='one_to_one')
    compact['error_sim']=compact.simulation-compact['mean']
    tab(560,'calibration',compact)
    table=[]
    for (tag,d,m,k),v in data.groupby(['study','axes','options','cycles']):
        radius=6 if tag=='bciaut'else 3
        ref=overlap(np.arange(d*m*k),radius)
        rec=predict(d,m,ref)
        table.append(dict(study=tag,axes=d,choices=m,cycles=k,decisions=len(v),graphs=v.graph_id.nunique(),
               empirical_geometry=v.rate.mean(),regular_span=radius,regular=rec['rate'],
               exact_chance=rec['chance'],excess=rec['rate']-rec['chance']))
    tab(560,'regular',table)
    print(compact.round(8).to_string(index=False))


if __name__=='__main__':run()
