"""S589. Conditional choice count on all actual Lee and ds005028 RC packets."""
from fractions import Fraction
from math import factorial
import numpy as np
import pandas as pd
from flash_exact import graph,pattern,probabilities,row_column
from layout_replay import sources,ROOT,BASE,tab,base,assess


def summarize(a,sig,t=None):
    p=probabilities(*a,sig)
    if t is not None:return np.array(p[t],float)
    return np.array([float(sum(x,Fraction())/len(p))for x in zip(*p)])


def run():
    new=graph(base()[:12]);log=[]
    for ds,p,v,signals,tables,y in sources():
        for i,(x,A,j)in enumerate(zip(signals,tables,y)):
            role=A[:12,j].astype(bool)
            a=x[:12][role];b=x[:12][~role]
            sig=pattern(a,b)
            graph0=graph(A[:12])
            orig,amb=summarize(graph0,sig,int(j))
            old,loss=summarize(graph0,sig)
            fresh,freshloss=summarize(new,sig)
            reference=float(row_column(*a,b))
            if ds=='RC':assert old==reference==orig and loss==amb==0.
            assert freshloss==0.
            effect=fresh-old
            other=(fresh+freshloss)-(old+loss)
            np.testing.assert_allclose(effect,loss-freshloss+other,atol=1.e-13)
            log.append(dict(dataset=ds,p=p,v=v,i=i,same_cell=orig,fresh_old=old,fresh_new=fresh,
                rc=reference,ambiguity_old=loss,ambiguity_new=freshloss,
                advantage=effect,other=other,versus_rc=fresh-reference))
    df=pd.DataFrame(log)
    dest=BASE/'s589out';dest.mkdir(exist_ok=True)
    df.to_csv(dest/'packets.csv',index=False)
    a=pd.read_csv(ROOT/'results/S588/arms.csv')
    u=pd.read_csv(ROOT/'results/S588/differences.csv')
    out=[];tests=[]
    for ds,b in df.groupby('dataset'):
        g=b.drop(columns=['v','i']).groupby('p').mean(numeric_only=True)
        v=a[(a.dataset==ds)&(a.sequences==1)].iloc[0]
        q=u[(u.dataset==ds)&(u.sequences==1)&(u.method=='fresh_new')].iloc[0]
        avg=g.mean().to_dict()
        out.append(dict(dataset=ds,people=len(g),commands=len(b),assignments=36*2*factorial(10),
           **avg,simulation=q['mean'],simulation_se=q.mc_se,
           difference_se=(q['mean']-avg['advantage'])/q.mc_se))
        for k in ['advantage','other','ambiguity_old','versus_rc']:
            tests.append(dict(dataset=ds,quantity=k,**assess(g[k].values,589)))
    tab(589,'exact',out);tab(589,'uncertainty',tests)
    print(pd.DataFrame(out).round(7).to_string(index=False))
    print(pd.DataFrame(tests)[['dataset','quantity','n','mean','lo','hi']].round(6).to_string(index=False))


if __name__=='__main__':run()
