"""Exact decomposition of off-axis error covariation with the reconstructed drive."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,json
import numpy as np
import pandas as pd
from assignment_spectrum import CONFIG,jobs
from source_attribution import location
from public_files import ROOT
from stieger_eeg import digest
from controller import MAPS
from octave import signs
from stats_common import describe,holm
from detection_limits import sensitivity

PARTS=['below8','8to10p5','10p5to13p5','13p5to16','16to32','32to64','64to125','125plus']
EXTRA=['alpha','high','alpha_minus_high','total','lowpass','finite_difference','log_high']
FAMILIES=['Stieger_MI','Crossed_MI','Crossed_OSA']

def residual(y,u):
    w=signs(y,u).astype(float)
    for command in np.unique(y):
        w[y==command]-=w[y==command].mean()
    return w

def compute(sign,runs,vec):
    # A common data unit for signed amplitude and every component derivative.
    v=runs['amplitude']@vec
    sd=v.std(0)
    if np.any(sd<=0):raise ValueError('No amplitude spread')
    full=(sign@v)/sd
    low=(sign@(runs['low']@vec))/sd
    h=runs['high_log']@vec
    high=(sign@h)/h.std(0)
    for basis in ['fourier','cosine']:
        terms=np.einsum('ntck,c->ntk',runs[basis],vec)
        z=np.einsum('n,ntk->tk',sign,terms)/sd[:,None]
        np.testing.assert_allclose(z.sum(-1),full,atol=2e-8)
        alpha=z[:,1:4].sum(-1)
        hf=z[:,6:].sum(-1)
        for i,window in enumerate('BCD'):
            out=dict(zip(PARTS,z[i]))
            out.update(alpha=alpha[i],high=hf[i],alpha_minus_high=alpha[i]-hf[i],
                     total=full[i],lowpass=low[i],finite_difference=full[i]-low[i],log_high=high[i])
            yield basis,window,out

def record(tags,a,y,u):
    w=residual(y,u)
    out=[]
    for k in (0,1):
        keep=(y-1)//2!=k
        for mode in (['MI'] if tags['dataset']=='Stieger' else ['MI','OSA']):
            b=np.asarray(MAPS[mode][k])[:a['amplitude'].shape[2]]
            for basis,win,z in compute(keep*w,a,b):
                out.append(dict(**tags,axis='xy'[k],mode=mode,basis=basis,window=win,
                               active=CONFIG[tags['task']][k]==mode,trials=int(keep.sum()),**z))
    return out

def one(job):
    base,rec=job
    ds,path,person,visit,task,h=rec
    tags=dict(dataset=ds,person=person,visit=visit,task=task)
    meta=json.loads(path.with_suffix('.json').read_text())
    if ds=='Stieger':name=meta['name'];h=meta['sha256_original']
    else:name=path.name
    f=location(base,ds,name)
    r=json.loads(f.with_suffix('.json').read_text())
    assert r['sha256']==h and r['hash']==digest(f)
    with np.load(f) as q:arrays={k:q[k] for k in ['amplitude','fourier','cosine','low','high_log']}
    with np.load(path) as orig:
        if ds=='Forenzo':return record(tags,arrays,orig['Y'],orig['U'])
        k=orig['keys'];k=k[k[:,1]==3]
        out=[]
        for ix in np.split(np.arange(len(k)),6):
            assert np.ptp(k[ix,2])==0
            out.extend(record(tags,{z:v[ix] for z,v in arrays.items()},k[ix,4],k[ix,5]))
        return out

def aggregate(table):
    keep=PARTS+EXTRA
    ixs=['dataset','task','mode','active','person','visit','axis','basis','window']
    sums=table.groupby(ixs)[['trials']+keep].sum()
    x=100*sums[keep].div(sums.trials,axis=0)
    assert np.isfinite(x.values).all()
    x=x.reset_index()
    sets=[]
    for mode in ['MI','OSA']:
        q=x[(x['mode']==mode)&x.task.isin(['MIOSA1','MIOSA2'])]
        a=q[q.active].set_index(['basis','window','axis','person','visit'])[keep].sort_index()
        b=q[~q.active].set_index(['basis','window','axis','person','visit'])[keep].sort_index()
        assert a.index.equals(b.index) and len(a)==73*2*2*3
        for name,frame in [('Active',a),('Inactive',b),('Crossed',a-b)]:
            sets.append(frame.reset_index().assign(group=name+'_'+mode))
    for (ds,task),g in x[x.task.isin(['MI','OSA'])&x.active].groupby(['dataset','task']):
        sets.append(g[keep+['basis','window','axis','person','visit']].assign(group=ds+'_'+task))
    m=pd.concat(sets,ignore_index=True)
    by=m.groupby(['group','basis','window','person','axis'])[keep].mean()
    both=by.groupby(['group','basis','window','person']).mean().reset_index().assign(axis='both')
    person=pd.concat([by.reset_index(),both])
    np.testing.assert_allclose(person[PARTS].sum(1),person.total,atol=1e-7)
    rows=[];test=[]
    for (name,basis,win,axis),q in person.groupby(['group','basis','window','axis']):
        s=dict(group=name,basis=basis,window=win,axis=axis)
        assert q.person.nunique()==len(q)
        for label in keep:
            v=q[label].values
            rows.append(dict(**s,component=label,n=len(v),mean=v.mean(),sd=v.std(ddof=1),positive=sum(v>0)))
            if win!='D' or axis!='both' or name not in FAMILIES:continue
            main=basis=='fourier' and label in ('alpha','high','alpha_minus_high')
            test.append(dict(**s,component=label,contrast=name+'_'+label,primary=main,**describe(v)))
    t=pd.DataFrame(test)
    assert sum(t.primary)==9
    t.loc[t.primary,'holm']=holm(t.loc[t.primary,'p'])
    return rows,t

def run(base,dest,workers):
    source=list(jobs(base))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        table=pd.DataFrame([r for rows in pool.map(one,[(base,x) for x in source],chunksize=6) for r in rows])
    results,tests=aggregate(table)
    dest.mkdir(exist_ok=True,parents=True)
    tests.to_csv(dest/'effects.csv',index=False)
    pd.DataFrame(results).to_csv(dest/'components.csv',index=False)
    pd.DataFrame(sensitivity(tests,'S56')).to_csv(dest/'sensitivity.csv',index=False)
    print(tests[tests.primary][['group','component','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))
    print(tests[tests.basis=='fourier'].pivot(index='component',columns='group',values='estimate').round(5))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
