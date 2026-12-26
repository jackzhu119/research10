"""S345. The two-choice labels have two exactly equivalent codings.

A,B and C,D are target and distractor signs, respectively at the former
and current display. Congruence signs are AB and CD. Repeat signs are
AC and BD. Thus (AB)(CD)=(AC)(BD), and (AB)(CD)(AC)=BD. On ANY common
16-cell response table, using uniform target averaging in each congruency
cell, the congruency interaction equals the target-repetition times
distractor-repetition interaction. Its same-minus-changed target gap is
exactly four times the distractor repetition mean effect. The latter
difference uses means over the eight cells with the corresponding sign.
These are algebraic identities, not competing discoveries.

Check the actual estimated tables without reusing the S344 score
operators. Construct each per-person arm coordinate from the probability
of the complete observed prefix divided into its common background law.
"""
import numpy as np
import pandas as pd
from itertools import product
from scipy.special import gammaln
from measure_source import BASE,ROOT
from arrow_swap import loo,feature
from stats_common import describe
def arm_codes():
    s=np.array(list(product(range(4),repeat=2)))
    target=1-2*(s%2);other=target*(1-2*(s//2))
    return np.column_stack([target[:,0],other[:,0],target[:,1],other[:,1]])
def aliases(table):
    a,b,c,d=arm_codes().T
    # Derive the repeat contrast by direct four-cell aggregation.
    temp=lambda j,k:np.mean(table[...,((a==c)==j)&((b==d)==k)],axis=-1)
    difference=temp(1,1)-temp(1,0)-temp(0,1)+temp(0,0)
    flanker=table[...,b==d].mean(-1)-table[...,b!=d].mean(-1)
    target=table[...,a==c].mean(-1)-table[...,a!=c].mean(-1)
    y=(a==b);z=(c==d)
    def interaction(keep):
        val=lambda j,k:table[...,(y==j)&(z==k)&keep].mean(-1)
        return val(1,1)-val(1,0)-val(0,1)+val(0,0)
    shared=interaction(np.ones(16,bool));same=interaction(a==c);other=interaction(a!=c)
    np.testing.assert_allclose(shared,difference,atol=1.e-12)
    np.testing.assert_allclose(same-other,4*flanker,atol=1.e-12)
    return dict(shared=difference,same=same,opposite=other,flanker=flanker,target=target,
           complete=temp(1,1),neither=temp(0,0),only_target=temp(1,0),only_flanker=temp(0,1))
def log_prob(totals,counts):
    k=counts.sum(-1)
    return ((gammaln(totals+1)-gammaln(totals-counts+1)).sum(-1)
           -gammaln(totals.sum()+1)+gammaln(totals.sum()-k+1))
def moments(x,pid,Y,lag,part):
    t=np.arange(2 if part=='current'else 3,34)
    a=x[:,t-lag];b=x[:,t];item=4*a+b
    M=feature(a,b)
    obs=Y[:,t if part=='current'else t-3]
    P=loo(M,obs,pid)
    total=np.eye(4,dtype=int)[x].cumsum(1)[:,t]
    rest=total-np.eye(4,dtype=int)[a]-np.eye(4,dtype=int)[b]
    num=log_prob(np.full(4,8),rest)
    den=log_prob(np.full(4,10),total)
    ratio=np.exp(num-den)
    assert np.isfinite(ratio).all()
    for label,y in [('raw',obs),('adjusted',obs-P)]:
        scores=np.eye(16)[item]*ratio[...,None]
        out=[]
        for j in np.unique(pid):
            ix=pid==j
            out.append(np.einsum('bti,btj->ji',scores[ix],y[ix])/(ix.sum()*len(t)))
        a0=np.stack(out)
        yield label,aliases(a0)
def run():
    out=ROOT/'results/S345';out.mkdir(exist_ok=True)
    rows=[]
    with np.load(BASE/'s344arrays/native.npz',allow_pickle=False)as t:
        x=t['stim'];p=t['person'];Y=np.stack([t[k]for k in ['correct','available','time']],axis=-1)
    prior=pd.read_csv(BASE/'s344out/scores.csv.gz')
    ref=prior[prior.subset=='all'].set_index(['rule','outcome','lag','part','model','person']).effect
    for lag,part in [(1,'current'),(2,'current'),(2,'prior')]:
        for rule,vals in moments(x,p,Y,lag,part):
            for i,endpoint in enumerate(['correct','available','time']):
                v=ref.xs((rule,endpoint,lag,part),level=['rule','outcome','lag','part'])
                for key,u in vals.items():
                    gap=np.nan
                    if key in ['shared','same','opposite']:
                        gap=np.max(abs(v.loc[key].sort_index().to_numpy()-u[:,i]))
                    if key=='flanker':
                        gap=np.max(abs((v.loc['same']-v.loc['opposite']).sort_index().to_numpy()-4*u[:,i]))
                    if np.isfinite(gap):assert gap<1.e-9
                    rows.append(dict(lag=lag,part=part,rule=rule,endpoint=endpoint,key=key,
                         average=u[:,i].mean(),sd=u[:,i].std(ddof=1),positive=np.sum(u[:,i]>0),max_gap=gap))
    g=pd.DataFrame(rows);g.to_csv(out/'identities.csv',index=False)
    print('checks',g.max_gap.notna().sum()*40,'error',g.max_gap.max())
    print(g.query('lag==1 and part=="current" and rule=="adjusted" and endpoint=="correct"')[['key','average','sd','positive']].round(6).to_string(index=False))
if __name__=='__main__':run()
