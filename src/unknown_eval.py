"""S156. Hide true phases by running every possible crop. No cut point selected."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import pandas as pd
import numpy as np
from stats_common import describe,holm
from multisite_source import sha
from quota import outcomes
from unknown_order import all_starts,replay,fraction,evidence
from translation import train
from order_generalize import read

def sources(base,folder):
    for row in pd.read_csv(base/'s155/receipts.csv').itertuples():
        f=base/'s155'/row.file
        if sha(f)!=row.sha256:raise ValueError
        with np.load(f) as v:
            g=v['G']*v['scale'];k=len(g)
            for name in v.files:
                if not name.startswith('run') or not name.endswith('_score'):continue
                run=int(name[3:].split('_')[0])
                yield row.study,row.person,row.day,run,v[name]*v['scale'],g,v[f'run{run}_y']
    b=read(base/'new/GrazInputs')
    for p in range(1,10):
        training=[q for (study,i,d,r),q in b.items() if i==p and d==1]
        x,y=[np.concatenate([q[k] for q in training]) for k in ['task','y']]
        m=train(x,y,4)
        np.savez_compressed(folder/f'Graz-fit-{p:02}.npz',**vars(m.model),G=m.G,center=m.center,
          scale=m.a,held=m.held,fold=m.fold,y=y)
        for r in range(1,7):
            v=b['Graz',p,2,r]
            yield 'Graz',p,2,r,m.predict(v['task'])*m.a,m.G*m.a,v['y']

def trial(args):
    folder,(study,p,d,run,r,g,y)=args
    n,k=r.shape
    key=dict(study=study,person=p,day=d,run=run,classes=k)
    slider=all_starts(r-.5*np.diag(g))
    stress=np.stack([all_starts(r-.5*np.diag(g)+g[h]) for h in range(k)])
    np.testing.assert_allclose(stress[:,:,0],np.broadcast_to(slider[:,0],stress[:,:,0].shape),atol=1.e-9)
    rows=[];phases=[];meta=dict(y=y,r=r,g=g)
    for c in range(k):
        actions,experts,ends,history=replay(r[c:],g,slider[c:])
        # Only now reveal the crop to the evaluation code.
        correct=(-c)%k
        if study!='Graz':
            y0=y[c+correct:];assert (np.sort(y0.reshape(-1,k),axis=1)==np.arange(k)).all()
        actions['aligned']=experts[correct]
        actions['misaligned']=experts[(correct+1)%k]
        for method,q in actions.items():
            u=outcomes(y[c:],q)
            rows.append(dict(**key,crop=c,method=method,n=len(q),**{m:t.mean() for m,t in u.items()}))
            meta[f'{method}_{c}']=q
        meta[f'experts_{c}']=experts;meta[f'evidence_{c}']=ends;meta[f'history_{c}']=history
        for i,method in enumerate(['invariant','iid']):
            z=ends[i]
            blocks=(n-c-k+1)//(2*k)
            shifted=stress[:,c:,:][:,np.arange(k)[:,None]+np.arange(blocks)*2*k,i].sum(2)
            phases.append(dict(**key,crop=c,method=method,n=n-c,blocks=blocks,guess=fraction(z,correct)*100,
                true_phase=z[correct],contrast=z[correct]-np.delete(z,correct).mean(),maximum=max(z),
                after_shift=100*np.mean([fraction(t,correct) for t in shifted]),
                score_shift=np.mean(abs(shifted-z)),gain=100*fraction(z,correct)-100/k))
    f=folder/f'{study}-{p:02}-{d}-{run}.npz'
    np.savez_compressed(f,**meta)
    return rows,phases,dict(**key,file=f.name,sha256=sha(f),bytes=f.stat().st_size)

def summarize(t,phase,dest):
    fields=['accuracy','log_score','brier']
    a=t.copy();keys=['study','method','person','crop']
    for h in fields:a[h]*=a.n
    s=a.groupby(keys)[fields+['n']].sum()
    for h in fields:s[h]/=s.n
    pp=s.groupby(keys[:3])[fields].mean()
    act=pp.groupby(keys[:2]).mean();act['people']=pp.groupby(keys[:2]).size()
    act['trials_c0']=t[t.crop==0].groupby(keys[:2]).n.sum()
    act.to_csv(dest/'decisions.csv')
    fields=['guess','gain','true_phase','contrast','maximum','after_shift','score_shift']
    q=phase.groupby(keys)[fields].mean().groupby(keys[:3]).mean()
    a=q.groupby(keys[:2]).mean()
    a['people']=q.groupby(keys[:2]).size()
    a.to_csv(dest/'phase.csv')
    r=[]
    for study in sorted(t.study.unique()):
        v=pp.loc[study]
        u=q.loc[study]
        delta=lambda left,right,m:v.loc[left,m]-v.loc[right,m]
        tests={'phase':u.loc['invariant','gain'],'evidence':u.loc['invariant','contrast'],
               'iid_phase':u.loc['iid','gain'],'accuracy':delta('invariant','unary','accuracy'),
               'learn':delta('invariant','static','log_score'),'static':delta('invariant','static','accuracy'),
               'iid':delta('invariant','iid','log_score'),'score':delta('invariant','unary','log_score'),
               'room':delta('aligned','invariant','accuracy'),'known':delta('aligned','unary','accuracy')}
        for metric,x in tests.items():
            flag=study in ['HGD','MI4','Sun'] and metric in ['phase','accuracy','learn']
            r.append(dict(study=study,comparison=metric,primary=flag,**describe(x)))
    d=pd.DataFrame(r);assert d.primary.sum()==9
    # Observed HGD phase hits the ceiling in every person. A finite t
    # statistic does not exist. Retain missing p, label the sign fallback,
    # and also report an all-sign family for a consistent sensitivity.
    d['test']=np.where(np.isfinite(d.p),'t','exact_sign')
    d['p_used']=d.p.fillna(d.sign_p)
    d.loc[d.primary,'holm']=holm(d.loc[d.primary,'p_used'])
    d.loc[d.primary,'sign_holm']=holm(d.loc[d.primary,'sign_p'])
    d.to_csv(dest/'effects.csv',index=False)
    print(a.round(3).to_string())
    print(act.accuracy.unstack(1).round(3).to_string())
    print(d[d.primary][['study','comparison','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))

def synthetic(dest):
    rng=np.random.default_rng(20261221);out=[]
    for k in [2,4,5]:
        n=10000;b=rng.normal(size=(n,2*k,k))
        iid=rng.integers(k,size=(n,2*k))
        exact=rng.random((n,2,k)).argsort(-1).reshape(n,2*k)
        global2=np.take_along_axis(np.tile(np.arange(k),(n,2)),rng.random((n,2*k)).argsort(-1),axis=1)
        for name,z in [('iid',iid),('coarse',global2),('fine',exact)]:
            x=b+1.25*np.eye(k)[z]
            a=evidence(1.25*x)
            for j,tag in enumerate(['conditional','ordinary']):
                w=np.exp(a[:,j])
                out.append(dict(scenario=name,k=k,statistic=tag,pairs=n,mean=w.mean(),se=w.std(ddof=1)/np.sqrt(n),mean_log=a[:,j].mean()))
    t=pd.DataFrame(out);t.to_csv(dest/'simulation.csv',index=False)
    print(t.query("statistic=='conditional'").round(4).to_string(index=False))
def run(base,folder,dest):
    folder.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    synthetic(dest)
    with ProcessPoolExecutor(3) as pool:q=list(pool.map(trial,[(folder,w) for w in sources(base,folder)]))
    t=pd.DataFrame([r for a,b,c in q for r in a]);phase=pd.DataFrame([r for a,b,c in q for r in b])
    t.to_csv(folder/'decisions.csv',index=False);phase.to_csv(folder/'phase.csv',index=False)
    pd.DataFrame([c for a,b,c in q]).to_csv(folder/'receipts.csv',index=False)
    summarize(t,phase,dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
