"""S92. Conditional label shuffles over matched complete prefixes."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from stats_common import describe,holm
from blocked_signal import unit,rank_bounds
from repr_blocks import stieger
DRAWS=19999
RULES={'group':['person','group','prefix'],'visit':['person','visit','prefix'],'prefix':['person','prefix']}

def schedule(job):
    base,p,*correction=job
    out=[]
    for b in stieger(base,p,*correction):
        if b.axis=='LR':continue
        w=2*b.dim
        y=b.command[b.run==1][:24].reshape(-1,w)
        assert np.array_equal(np.sort(y,axis=1),np.broadcast_to(np.arange(w)+1,y.shape))
        if b.axis!='2D':continue
        a=b.actual[:24].reshape(-1,w)
        for cycle,(cmd,ans) in enumerate(zip(y,a,strict=True)):
            for k in (1,2):
                if cmd[k]>2:continue
                out.append(dict(person=p,slot=k+1,command=cmd[k],cycle=cycle+1,earlier=bool(np.any(cmd[:k]<=2)),
                                hit=int(cmd[k]==ans[k]),down=int(ans[k]==4)))
    return unit(job),pd.DataFrame(out)

def permute(scores,f,rng,draws):
    """Two complete scores, centered rank-sums of the positive class."""
    n=len(scores)
    if not 0<f<n:raise ValueError('No overlap')
    ranks=rankdata(scores,axis=0)-(n+1)/2
    # Row subsets from random permutations, without reordering the EEG or its mask.
    a=rng.random((draws,n))
    selected=np.argpartition(a,f-1,axis=1)[:,:f]
    return ranks[selected].sum(1)

def collect(t,cols,rng,draws):
    keys=['B','D','A','B_other','D_other','A_other']
    diff=np.zeros((draws,2))
    result=[];kept=groups=total=0
    for p,q in t.groupby('person'):
        w=np.zeros((len(keys),5))
        ref=np.zeros((draws,2))
        for _,z in q.groupby(cols,sort=True):
            total+=1
            pos=z.positive.to_numpy()
            if pos.all() or not pos.any():continue
            kept+=len(z);groups+=1
            if draws:ref+=permute(z[['D','B']].to_numpy(),int(pos.sum()),rng,draws)
            for i,k in enumerate(keys):
                lo,hi,_,n,m=rank_bounds(z[k][pos],z[k][~pos])
                w[i]+=[lo*m,hi*m,n,m,lo*m]
        den=w[0,3]
        if den==0:continue
        diff+=ref/den
        w[:,:2]/=den
        result.append(w)
    a=np.stack(result)
    info=dict(people=t.person.nunique(),paired=len(result),events=len(t),matched=kept,strata=total,overlap=groups)
    return keys,a,100*diff/len(result),info

def signal(t):
    rng=np.random.default_rng(122092)
    scores=[];design=[];effects=[]
    for axis,z in t.groupby('axis'):
        for rule,cols in RULES.items():
            draws=DRAWS if rule=='group' else 0
            keys,x,dist,info=collect(z,cols,rng,draws)
            tag=dict(axis=axis,match=rule)
            design.append(dict(**tag,**info))
            y=100*x[...,0]
            for k,h in enumerate(keys):
                scores.append(dict(**tag,measure=h,pairs=int(x[:,k,3].sum()),observed=int(x[:,k,2].sum()),
                   best_case=100*x[:,k,1].mean(),**describe(y[:,k],null=50.)))
            for h,u,v in [('D_vs_chance',y[:,1]-50,dist[:,0]),('D_minus_B',y[:,1]-y[:,0],dist[:,0]-dist[:,1])]:
                p=(1+np.count_nonzero(abs(v)>=abs(u.mean())-1.e-10))/(draws+1) if draws else None
                effects.append(dict(**tag,contrast=h,draws=draws,p_permutation=p,**describe(u)))
    e=pd.DataFrame(effects)
    main=e.match.eq('group')
    assert main.sum()==4
    e.loc[main,'holm']=holm(e.loc[main,'p_permutation'])
    return dict(support=pd.DataFrame(design),scores=pd.DataFrame(scores),changes=e)

def position(t):
    rows=[];totals=[]
    for block,g in [('first',t[t.cycle==1]),('later',t[t.cycle>1])]:
        tot=g.groupby(['slot','command','earlier']).agg(events=('hit','size'),hit=('hit','sum'),down=('down','sum')).reset_index()
        totals.append(tot.assign(quartets=block))
        for slot,q in [('both',g),('second',g[g.slot==2]),('third',g[g.slot==3])]:
            grouped=q.groupby(['person','slot','command','earlier'])
            for k in ('hit','down'):
                z=grouped[k].mean().unstack().dropna()
                v=100*(z[True]-z[False]).groupby('person').mean()
                if len(v)<2:continue
                rows.append(dict(quartets=block,slot=slot,quantity=k,matched_cells=len(z),**describe(v)))
    return dict(position=pd.concat(totals,ignore_index=True),position_changes=pd.DataFrame(rows))

def run(base,dest,j,correction=None):
    with ProcessPoolExecutor(max_workers=j) as pool:res=list(pool.map(schedule,[(base,p,correction) for p in range(1,63)]))
    t,z=[pd.concat(a,ignore_index=True) for a in zip(*res,strict=True)]
    assert len(t)==2392 and t.prefix.map(len).max()==2
    out={**signal(t),**position(z)}
    dest.mkdir(exist_ok=True,parents=True)
    for key,r in out.items():r.to_csv(dest/(key+'.csv'),index=False)
    print(out['support'].to_string(index=False))
    print(out['changes'].query("match=='group'")[['axis','contrast','estimate','lo','hi','p_permutation','holm']].round(5).to_string(index=False))
    print(out['scores'].query("match=='visit' and measure in ['B','D','A']")[['axis','measure','pairs','n','estimate','lo','hi']].round(2).to_string(index=False))
    print(out['position_changes'].query("slot=='both'")[['quartets','quantity','estimate','lo','hi','n']].round(2).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
