"""S181. Frozen prediction replay. Pass test labels to the evaluator only."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from choice_transfer_eval import sources
from joint_risk import predict,measure
from stats_common import describe,holm

def replay(r,G,g,quota,previous):
    K=len(quota);N=sum(quota)
    raw=g*(r-.5*np.diag(G));off=np.zeros_like(r)
    if previous:off[1:]=np.cumsum(g*r[:-1],axis=0)/np.arange(1,len(r))[:,None]
    scores,risk,steps=predict(raw.reshape(-1,N,K),quota,off.reshape(-1,N,K),detail=True)
    for ref in ['quota','joint','curvature']:
        np.testing.assert_allclose(scores[ref][:,0],scores['unary'][:,0],atol=1e-9)
        np.testing.assert_allclose(scores[ref][:,-1],scores['quota'][:,-1],atol=1e-9)
    return {k:a.reshape(-1,K) for k,a in scores.items()},risk,steps

def evaluate(y,scores,risk,steps,quota):
    N=sum(quota);pos=np.arange(len(y))%N+1
    out=[]
    for k,a in scores.items():
        v=measure(y,a,quota)
        gain,regret,obj=(risk[k].reshape(-1,3).T if k!='unary' else np.zeros((3,len(y))))
        out.append(pd.DataFrame(dict(position=pos,method=k,steps=np.tile(steps,len(y)//N),**v,
            gain=gain,regret=regret,objective=obj/2)))
    return pd.concat(out,ignore_index=True)

def frozen(root):
    for tag,y,r,G,g,z,p in sources(root):
        quota=(1,)*tag['k']
        for base in ['previous','cal']:
            scores,risk,c=replay(r,G,g,quota,base=='previous')
            np.testing.assert_allclose(scores['unary'],z[p+base],atol=1e-9)
            np.testing.assert_allclose(scores['quota'],z[p+base+'_prefix'],atol=1e-9)
            yield evaluate(y,scores,risk,c,quota).assign(**tag,base=base)

FIELDS=['total','choice','joint','exposure','accuracy','gain','regret','objective']
def delta_table(t):
    s=t.unstack('method')
    rows=[]
    for k in ['unary','quota','curvature']:
        for name in ['total','choice','joint','accuracy','objective']:
            v=s[name].joint-s[name][k]
            rows.append(dict(against=k,measure=name,**describe(v)))
    return rows

def summarize(t,dest):
    dest.mkdir(exist_ok=True,parents=True)
    keys=['study','signal','base','method']
    q=t.groupby(keys+['person'])[FIELDS].mean()
    s=q.groupby(keys).mean().join(t.groupby(keys).agg(people=('person','nunique'),n=('total','size'),max_steps=('steps','max')))
    s.to_csv(dest/'scores.csv')
    t.groupby(keys+['position','person'])[FIELDS].mean().groupby(keys+['position']).mean().to_csv(dest/'position.csv')
    main=q.reset_index().query('base=="previous" and signal=="task" and study!="Tava3"')
    e=pd.DataFrame([dict(study=k,**r) for k,v in main.groupby('study')
        for r in delta_table(v.set_index(['person','method'])[FIELDS])])
    test=e.measure.eq('joint')
    assert test.sum()==15
    e.loc[test,'holm']=holm(e.p[test]);e.loc[test,'sign_holm']=holm(e.sign_p[test])
    e.to_csv(dest/'effects.csv',index=False)
    print(e[test][['study','against','estimate','lo','hi','positive','holm','sign_holm']].round(7).to_string(index=False))
    print(e[e.against.eq('quota')].pivot(index='study',columns='measure',values='estimate').round(6).to_string())

def run(root,log,dest):
    t=pd.concat(frozen(root),ignore_index=True)
    log.mkdir(exist_ok=True,parents=True)
    t.to_csv(log/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    summarize(t,dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
