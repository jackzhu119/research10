"""S713. Calibration-only plans and disjoint forward assessments."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from rotation_decomposition import save
from typing_packets import digest
from count_ledger import Ledger,pairs,rate
from temporal_folds import contact,cut
from transport_inputs import verify_input
import moabb_native as native

GROUPS=('ALS','Matrix','Guger','Lee','Eye','Won')
NAMES=dict(zip(GROUPS,('008-2014','009-2014','003-2015')))
NREP=8;NF=5
ARMS=('event','round','command')
DIR=BASE/'s713plans';SCORES=BASE/'s713scores'
WAVE=BASE/'s565views'
SHAPE={'ALS':(15,20),'Matrix':(12,6),'Guger':(5,5),'Lee':(33,36),'Eye':(20,30),'Won':(10,28)}
ROSTER={'ALS':range(1,9),'Matrix':range(1,11),'Guger':range(1,11),'Lee':range(3,55),
        'Eye':range(2,32),'Won':sorted(set(range(1,56))-{4})}
ALL=tuple((g,i,v)for g in GROUPS for i in ROSTER[g]for v in ([1,2]if g=='Lee'else [1]))
assert len(ALL)==216 and sum(map(len,ROSTER.values()))==164


def shape(g,i):
    # S623 raw trigger verification: one original file starts at trial 2.
    return (19,30)if (g,i)==('Eye',8)else SHAPE[g]


def path(job,folder=DIR):return folder/('%s-%02d-%d.npz'%job)


def verify_inputs():
    native.confirm()
    for g in ('eye','won'):verify_input(g)
    t=pd.read_csv(ROOT/'results/S565/open_views.csv')
    for row in t.itertuples():
        paths=list((WAVE/row.tag).glob('open-*.npz'))
        assert digest(paths)==dict(files=row.files,size=row.size,sha256=row.sha256)
    assert len(t)==3


def calibration(g,i):
    groups=[native.record(NAMES[g],i,j)for j in range(3 if g=='Matrix'else 1)]
    first=groups[0]
    n,k,R=(first[k]for k in ('n','k','R'))
    assert all((a['n'],a['k'],a['R'])==(n,k,R)for a in groups)
    y=np.concatenate([v['y']for v in groups])
    x=np.concatenate([v['x']for v in groups])
    t=np.concatenate([v['tick']for v in groups])
    run=np.concatenate([np.full(len(v['y']),j,int)if g=='Matrix'
        else np.unique(v['run'],return_inverse=True)[1]for j,v in enumerate(groups)])
    q=SHAPE[g][0]*n*R
    test=np.arange(len(y))>=q
    if g=='Guger':
        assert np.array_equal(test,first['run']=='1test')and np.array_equal(~test,first['run']=='0train')
    if g=='Matrix':assert np.array_equal(test,run==2)
    if g=='ALS':assert len(y)==4200 and q==1800
    for j in np.unique(run):assert (np.diff(t[run==j])>0).all()
    assert contact(run,t,test.astype(int),int(first['width']))[1]==0
    return n,k,R,x,y,run


def lee(i,v):
    inputs=[];all_y=[];runs=[]
    for j,phase in enumerate(('train','test')):
        f=f'open-{i:02d}-{v}-{phase}.npz'
        with np.load(WAVE/'wave'/f)as z:
            c=z['sums'][:,4:16,:]*(z['scale']/50.)
            comp=z['x'].reshape(-1,12,4)
        with np.load(WAVE/'onset'/f)as z:
            t=z['t'];assert z['rate']==1000 and (np.diff(t)>0).all()
        with np.load(WAVE/'role'/f)as z:y=z['y'].astype(int)
        assert len(t)==len(y)==len(comp)==SHAPE['Lee'][j]*60 and c.shape==(len(y),12,4)
        a=c-c.mean(1,keepdims=True);a-=a.mean(2,keepdims=True)
        ref=comp-comp.mean(1,keepdims=True)
        np.testing.assert_allclose(a,ref,atol=2e-9,rtol=1e-8)
        inputs.append(a.transpose(0,2,1));all_y.append(y);runs.append(np.full(len(y),j,int))
    return 12,2,5,np.concatenate(inputs),np.concatenate(all_y),np.concatenate(runs)


def local(g,i):
    name=g.lower()
    if g=='Eye':nom=623;u=[1];n,k,R=6,1,3
    else:nom=624;u=[6,7,8,9,10,11];n,k,R=12,2,15
    root=BASE/f's{nom}views'
    inputs=[];all_y=[];runs=[];marks=[]
    for j in u:
        file=f'{name}_{i:03d}_{j:02d}.npz'
        with np.load(root/'input'/file)as z:
            x,a,f,l=(z[t]for t in ('local','design','train','calibration'))
        assert len(a)==len(x)==len(f)
        assert a.shape==(len(a),n*R,36)and x.shape==(len(a),n*R,96)
        if (~f).any():
            with np.load(root/'scoring'/file)as z:target=z['answer']
        else:target=np.empty(0,int)
        assert f.sum()==len(l)and len(target)==len(f)-len(l)
        idx=np.empty(len(a),int);idx[f]=l;idx[~f]=target
        assert idx.min()>=0 and idx.max()<36
        y=a[np.arange(len(a)),:,idx].astype(int).ravel()
        inputs.append(x.reshape(-1,12,8).transpose(0,2,1))
        all_y.append(y);runs.append(np.full(len(y),j,int));marks.extend(f.tolist())
    assert np.array_equal(marks,np.arange(len(marks))<shape(g,i)[0])
    return n,k,R,np.concatenate(inputs),np.concatenate(all_y),np.concatenate(runs)


def inputs(job):
    g,i,v=job
    if g in NAMES:n,k,R,x,y,r=calibration(g,i)
    elif g=='Lee':n,k,R,x,y,r=lee(i,v)
    else:n,k,R,x,y,r=local(g,i)
    past,future=shape(g,i);size=n*R
    assert len(x)==len(y)==len(r)==size*(past+future)
    assert np.isfinite(x).all()and np.isin(y,[0,1]).all()
    assert (y.reshape(-1,n).sum(1)==k).all()
    if g not in NAMES:
        for axis in [1,2]:np.testing.assert_allclose(x.mean(axis),0,atol=1.e-8,rtol=0)
    assert (r.reshape(-1,size)==r[::size,None]).all()
    q=past*size
    return int(n),int(k),int(R),x[:q].copy(),y[:q].astype(int),r[:q],x[q:].copy(),y[q:].astype(int)


def identity(values):
    h=hashlib.sha256()
    for a in values:
        a=np.ascontiguousarray(a)
        h.update(str((a.shape,a.dtype)).encode());h.update(a.tobytes())
    return h.hexdigest()


def make(job,n,k,R,y,run):
    g,i,v=job
    N=len(y);C=N//(n*R)
    f=np.full((NREP,3,N),-1,np.int8)
    records=[]
    b=run[::n*R];c=run[::n]
    for j in range(NREP):
        gen=np.random.default_rng([713,GROUPS.index(g),i,v,j])
        block=np.arange(C)%NF
        for h in np.unique(b):
            keep=b==h;block[keep]=gen.permutation(block[keep])
        f[j,2]=np.repeat(block,n*R)
        cycle=np.repeat(block,R)
        for h in np.unique(b):
            keep=c==h;cycle[keep]=gen.permutation(cycle[keep])
        f[j,1]=np.repeat(cycle,n)
        for h in np.unique(b):
            for label in (0,1):
                use=(run==h)&(y==label)
                f[j,0,use]=gen.permutation(f[j,2,use])
                check=[np.bincount(x[use],minlength=NF)for x in f[j]]
                for other in check[1:]:np.testing.assert_array_equal(check[0],other)
        assert f[j].min()==0 and f[j].max()==NF-1
    return f


def rates(y,plan,n,k,R):
    cycle=np.arange(len(y))//n
    t=Ledger(y,plan,cycle,n,k)
    value=0.
    for j in range(NF):
        m=plan==j
        value+=rate(pairs(y[m],t.q[m],np.zeros(m.sum(),int)))/NF
    return dict(forced=t.certain.sum(),quota=value,split_cycles=cut(plan,n)[0],split_commands=cut(plan,n*R)[0])


def build(job):
    g,i,v=job
    a=inputs(job)
    n,k,R,x,y,run,test,truth=a
    stamp=identity(a)
    f=make(job,n,k,R,y,run)
    assert np.isfinite(x).all()and np.isfinite(test).all()
    entries=[]
    for arm in range(3):
        rows=pd.DataFrame([rates(y,s,n,k,R)for s in f[:,arm]]).mean()
        if arm:assert rows.forced==0 and rows.quota==.5 and rows.split_cycles==0
        if arm==2:assert rows.split_commands==0
        entries.append(dict(dataset=g,arm=ARMS[arm],records=1,history=len(y),future=len(truth),
            calibration=shape(g,i)[0],assessment=SHAPE[g][1],**rows.to_dict()))
    save(path(job),fingerprint=stamp,fold=f,train=y,run=run,n=n,k=k,R=R,size=len(truth))
    return entries


def table(folder):
    return [dict(dataset=g,**digest([path(t,folder)for t in ALL if t[0]==g]))for g in GROUPS]


def verify(folder=DIR):
    lab='plans'if folder==DIR else'fits'
    assert table(folder)==pd.read_csv(ROOT/f'results/S713/{lab}.csv').to_dict('records')


def main():
    verify_inputs()
    with ProcessPoolExecutor(4)as p:rows=[u for z in p.map(build,ALL)for u in z]
    df=pd.DataFrame(rows)
    t=df.groupby(['dataset','arm']).agg({k:'mean'if k=='quota'else'sum'for k in df if k not in ('dataset','arm')}).reset_index()
    tab(713,'advance',t);tab(713,'plans',table(DIR));verify()
    print(t[t.arm=='event'].to_string(index=False))


if __name__=='__main__':main()
