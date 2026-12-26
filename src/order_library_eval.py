"""S285. Evaluate past groups only. Access current targets for audit after forecasts."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
from order_generalize import read
from order_library import run,evaluate
from side_filter import channel
from stats_common import describe,holm
ROOT=Path(__file__).resolve().parents[1]

def graz(base):
    dat=read(base/'GrazInputs')
    def path(i,h):
        return np.concatenate([dat['Graz',i,h,r]['y'] for r in range(1,7)])
    archive=np.stack([path(i,1)for i in range(1,10)])
    for i in range(1,10):
        y=path(i,2)
        tr=np.delete(archive,i-1,0)
        for sensor,s in zip(['active','early'],['task','pre']):
            name=base/f's182/Graz-{i:02}-{s}'
            with np.load(str(name)+'-fit.npz')as f,np.load(str(name)+'.npz')as m:
                a=f['scale']*(np.vstack([m[f'r{j}']for j in range(6)])-.5*np.diag(f['G']))
                np.testing.assert_array_equal(y,np.concatenate([m[f'y{j}']for j in range(6)]))
            yield 'Graz',i,2,sensor,a,tr,tr,4,y,(tr==y).all(1).any()

def yang(base):
    d=base/'s193'
    ref=pd.read_csv(d/'decisions.csv.gz',usecols=['sample','region','window','method','mode','person','run','position','label'])
    q=ref.query('sample=="primary" and method=="quota" and region=="posterior" and window=="action"')
    for (mode,i),g in q.groupby(['mode','person']):
        with np.load(d/f'primary-{mode}-{i:02}.npz')as f:
            a=f['scale']*f['raw'].reshape(2,3,4,20,4)[0]
            tr=f['archive'];assert tr.shape==(104,20)
            for j,r in enumerate(f['test_runs']):
                y=g[g.run==r].sort_values('position').label.to_numpy();assert len(y)==20
                for sensor,u in [('active',2),('early',0)]:
                    yield 'Yang'+str(mode),i,r,sensor,a[u,j],tr,tr,4,y,(tr==y).all(1).any()

def cmt(base):
    t=pd.read_csv(base/'s252/times.csv')
    archive=t.y.to_numpy().reshape(34,9,42)
    for i,g in t.groupby('person'):
        if not g.primary.iloc[0]:continue
        tr=np.delete(archive,i-1,0).reshape(-1,42)
        q=g[g.block<=4]
        for sensor,s in [('active','gaze'),('early','early')]:
            m=channel(q.s.to_numpy(),q[s].to_numpy())
            for r,h in g[g.block>=5].groupby('block'):
                v=h.y.to_numpy()
                np.testing.assert_array_equal(archive[i-1,r-1],v)
                x=np.log(m[:,h[s].to_numpy()+1].T)
                yield 'CMT',i,r,sensor,x,tr//3,tr%3,3,v%3,(tr==v).all(1).any()

def one(args):
    key,sample=args
    task,i,r,sensor,x,a,t,k,y,covered=sample
    rng=np.random.default_rng(285000000+key);g=(len(x)+3)//4
    shifts=8*rng.normal(size=(g,x.shape[1]))[np.arange(len(x))//4]
    z=np.vstack([rng.permutation(x[j:j+4])for j in range(0,len(x),4)])
    rows=[]
    def audit(condition,w,p):
        acc,bits=evaluate(p,y)
        for j,name in enumerate(('order','iid','slot')):
            wealth=w[:,j]/np.log(2)
            assert np.min(wealth)>=-1-1.e-9
            rows.append(dict(task=task,person=i,run=r,sensor=sensor,covered=covered,
                condition=condition,model=name,events=len(x),half=wealth[len(x)//8],
                terminal=wealth[-1],bottom=wealth.min(),accuracy=acc[j].mean(),
                score=bits[j].mean(),worst=bits[j].min()))
    w,p=run(x,a,t,k)
    audit('original',w,p)
    if sensor=='active':
        audit('shift',*run(x,np.roll(a,1,axis=1),np.roll(t,1,axis=1),k))
        audit('shuffled',*run(z,a,t,k))
        v,u=run(x+shifts,a,t,k)
        np.testing.assert_allclose(w[:,0],v[:,0],atol=1.e-10)
        np.testing.assert_allclose(p[0],u[0],atol=1.e-10)
        audit('offset',v,u)
    return rows

def summarize(raw,out):
    f=['half','terminal','accuracy','score']
    pieces=[];keys=['task','sensor','condition','model']
    for subset,d in [('all',raw),('seen',raw[raw.covered]),('novel',raw[~raw.covered])]:
        a=d.groupby(keys+['person'])[f].mean().groupby(keys).mean()
        b=d.groupby(keys).agg(people=('person','nunique'),runs=('person','size'),
            events=('events','sum'),lowest_evidence=('bottom','min'),lowest_score=('worst','min'))
        pieces.append(a.join(b).assign(stratum=subset).reset_index())
    s=pd.concat(pieces,ignore_index=True)
    s.to_csv(out/'means.csv',index=False)
    print(s.query('sensor=="active" and condition=="original" and (stratum=="all" or model=="order")')
          [['task','model','stratum','people','runs']+f].round(5).to_string(index=False))
    tests=[]
    for task,d in raw.groupby('task'):
        m=d.groupby(['sensor','condition','model','person'])[f].mean()
        a=m.loc['active','original','order']
        for name,z in [('order-over-shift',a.terminal-m.loc['active','shift','order'].terminal),
                   ('active-over-early',a.terminal-m.loc['early','original','order'].terminal),
                   ('forecast-over-slot',a.score-m.loc['active','original','slot'].score)]:
            tests.append(dict(task=task,contrast=name,**describe(z)))
    df=pd.DataFrame(tests)
    for k in ('p','sign_p'):df['holm_'+k]=holm(df[k])
    df.to_csv(out/'effects.csv',index=False)
    print(df[['task','contrast','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(6).to_string(index=False))

def main(base):
    out=ROOT/'results/S285';d=base/'s285'
    for f in out,d:f.mkdir(parents=True,exist_ok=True)
    cases=list(graz(base))+list(yang(base))+list(cmt(base))
    assert len(cases)==2*(9+27*8+33*5)
    with ProcessPoolExecutor(4)as pool:
        a=[r for runrows in pool.map(one,enumerate(cases),chunksize=4)for r in runrows]
    raw=pd.DataFrame(a)
    raw.to_csv(d/'runs.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    summarize(raw,out)
if __name__=='__main__':main(Path(sys.argv[1]))
