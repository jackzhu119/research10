"""S162. Fixed binary phase contrasts at disjoint time supports.

The target series starts at the second cue. If generated solely by the
previous movement, the expected origin moves by exactly one. These two
references are complements, not independent comparisons.
"""
import zipfile,sys,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from pause_transfer import edf,extract,anatomical,LEADS,TASKS,verify
from mi_four import tangent,covs
from multisite_source import ROOT,columns,sha
from external_signals import write
from wide_source import filtering
from long_signal import all_epochs
from blind_energy import score
from blind_energy_eval import masked
from unknown_order import fraction
from stats_common import describe,holm

def features(x,fs,t):
    """One stream. No label or nominal origin required."""
    if x.shape[0]!=17 or fs!=160 or len(t)<4:raise ValueError
    current=t[1:]
    if np.min(np.diff(t))<8.2*fs:raise ValueError
    v={}
    fixed=all_epochs(x[:14],current,fs)
    v['active_cov']=fixed['task']
    def epoch(w):
        i=current[:,None]+round(w*fs)+np.arange(fs)
        if i.min()<0 or i.max()>=x.shape[1]:raise ValueError('insufficient support')
        return x[:,i].transpose(1,0,2).astype(float)
    for key,start in [('second',1.5),('last',-1.),('before',-2.)]:
        z=epoch(start)
        v[key+'_cov']=covs(filtering(z[:,:14],fs,(8.,30.)))
        v[key+'_beta']=anatomical(z,fs)
    v['active_beta']=(anatomical(epoch(.5),fs)+v['second_beta'])/2
    a,v['pause_cov']=extract(x,fs,t[:-1]);v['pause_beta']=a[:,-1]
    return v

def capture(args):
    p,archive,ref,previous,folder=args
    buffers={};rows=[]
    with zipfile.ZipFile(archive) as z:
        for r in range(3,15):
            k=f'S{p:03}R{r:02}.edf';f=zipfile.Path(z,f'files/S{p:03}/'+k)
            assert hashlib.sha256(f.read_bytes()).hexdigest()==ref[k]
            x,names,c,h=edf(f);j=np.flatnonzero(c.code>0);t=c.start[j]
            assert c.fs==160 and (np.diff(j)==2).all()
            assert np.min(c.n[j[1:]])>=2.5*c.fs
            v=features(x[columns(names,LEADS)],c.fs,t)
            task=TASKS[(r-3)%4]
            v.update(run=np.full(len(t)-1,r),task=np.full(len(t)-1,task),prior=t[:-1],current=t[1:],
                     y=c.code[j[1:]]-1,old=c.code[j[:-1]]-1)
            for key,value in v.items():buffers.setdefault(key,[]).append(value)
            rows.append(dict(person=p,run=r,task=task,n=len(t)-1,
                             lead=(np.diff(t).min()/c.fs-6),last_end=(x.shape[-1]-t[-1])/c.fs))
    v={k:np.concatenate(z) for k,z in buffers.items()}
    f,signature=previous
    assert sha(f)==signature
    with np.load(f) as old:
        for k,u in [('run','run'),('task','task'),('prior','time'),('current','next_time'),
                    ('old','past'),('y','next'),('pause_cov','cov')]:
            np.testing.assert_array_equal(v[k],old[u])
        np.testing.assert_array_equal(v['pause_beta'],old['contrast'][:,-1])
    return dict(person=p,n=len(v['y']),**write(folder,f'S{p:03}',v)),rows

def get(archive,base,folder):
    folder.mkdir(exist_ok=True,parents=True)
    ref=verify(archive,base/'physio128').original.to_dict()
    other=pd.read_csv(ROOT/'results/S129/source.csv')
    ref.update({Path(r.source).name:r.sha256 for r in other.itertuples()})
    inp=base/'s149/inputs';old=pd.read_csv(inp/'receipts.csv')
    assert old.person.nunique()==len(old)==106
    jobs=[(r.person,archive,ref,(inp/r.file,r.sha256),folder) for r in old.itertuples()]
    with ProcessPoolExecutor(3) as ex: rec,runs=zip(*ex.map(capture,jobs))
    pd.DataFrame(rec).to_csv(folder/'receipts.csv',index=False)
    d=pd.DataFrame(sum(runs,[]))
    d.to_csv(folder/'runs.csv',index=False)
    print(d.groupby('task').agg(runs=('n','size'),n=('n','sum'),lead=('lead','min'),last=('last_end','min')))

def localize(x,lag):
    if len(x)<6:return dict(accuracy=50.,margin=0.,n=len(x),crop=0)
    v=score(masked(x,2),2)
    phase=(np.arange(2)+1+lag)%2
    return dict(accuracy=50*sum(fraction(a,j) for a,j in zip(v,phase)),
                margin=v[np.arange(2),phase].mean(),n=len(x),crop=masked(x,2).shape[1])

def outcomes(folder):
    for rec in pd.read_csv(folder/'receipts.csv').itertuples():
        f=folder/rec.file;assert sha(f)==rec.sha256
        with np.load(f) as z:data={k:z[k] for k in z.files if k not in ['old','y']}
        for r in range(3,15):
            i=data['run']==r;task=TASKS[(r-3)%4];index=int(task.startswith('BF'))
            for name in ['active','second','last','before','pause']:
                lag=int(name in ['pause','last','before'])
                for kind,x in [('cov',tangent(data[name+'_cov'][i],np.eye(13))),
                   ('beta',data[name+'_beta'][i,index,None]),('other',data[name+'_beta'][i,1-index,None])]:
                    yield dict(person=rec.person,run=r,task=task,signal=name,method=kind,lag=lag,**localize(x,lag))

def test(folder,dest):
    dest.mkdir(exist_ok=True,parents=True)
    t=pd.DataFrame(outcomes(folder))
    short=t[t.crop==0]
    (folder.parent/"s162out").mkdir(parents=True,exist_ok=True)
    assert len(short)==15 and (short.person==106).all() and (short.run==5).all() and (short.n==3).all()
    t.to_csv(folder.parent/'s162out'/'scores.csv',index=False)
    fields=['task','signal','method']
    v=t[t.crop>0].groupby(['person']+fields).accuracy.mean().groupby(level=fields).mean()
    v.to_csv(dest/'supported.csv')
    u=t.groupby(['person','task','signal','method'])[['accuracy','margin','n','crop']].mean().reset_index()
    assert len(u)==106*4*5*3
    tests=[];table=[]
    for main,key in [(False,u.task),(True,u.task.str[-2:])]:
        a=u.assign(group=key).groupby(['person','group','signal','method'])[['accuracy','margin']].mean().reset_index()
        for (task,name,method),v in a.groupby(['group','signal','method']):
            base=dict(task=task,signal=name,method=method)
            table.append(dict(**base,accuracy=v.accuracy.mean(),margin=v.margin.mean(),people=len(v)))
            primary=main and (name,method) in [('active','cov'),('pause','cov'),('pause','beta'),('last','cov')]
            tests.append(dict(**base,effect='vs_chance',primary=primary,**describe(v.accuracy-50)))
            if method!='beta':continue
            z=a[(a.group==task)&(a.signal==name)].pivot(index='person',columns='method',values='accuracy')
            for other in ['cov','other']:
                tests.append(dict(**base,effect='vs_'+other,primary=False,**describe(z.beta-z[other])))
    w=pd.DataFrame(table);w.to_csv(dest/'means.csv',index=False)
    h=pd.DataFrame(tests);p=h.primary
    assert p.sum()==8
    h.loc[p,'holm']=holm(h.p.fillna(h.sign_p)[p]);h.loc[p,'sign_holm']=holm(h.sign_p[p])
    h.to_csv(dest/'effects.csv',index=False)
    print(h[p][['task','signal','method','estimate','lo','hi','positive','negative','holm','sign_holm']].round(5).to_string(index=False))
    print(w[w.method!='other'].pivot(index=['signal','method'],columns='task',values='accuracy').round(2).to_string())
if __name__=='__main__':
    {'get':get,'test':test}[sys.argv[1]](*map(Path,sys.argv[2:]))
