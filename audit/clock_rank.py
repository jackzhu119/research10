"""S764. Four S752 offline model streams. No test labels during fitting."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from purged_train import predictions,HEADS
from terminal_access import (clk,FOCUS,ROOT,BASE,tab,OUT,groups,obtain,split_max,
                             seal,digest,save)
from stop_curve import curve

RANK=BASE/'s764ranks'


def folder(g):
    return RANK/('transfer'if g=='I'else 'original')


def tasks(panels):return [a for g in panels for a in clk.jobs(g)if a['phase']=='Test']


def path(a):return clk.name(a,folder(a['panel']))


def train_one(arg):
    (g,i,v,c),pack=arg
    a=[obtain(r,True)for r in pack['Train']]
    b=[obtain(r,False)for r in pack['Test']]
    x,y=[np.concatenate([d[k][d['keep']]for d in a])for k in ['x','role']]
    y=y.astype(int)
    initial=np.concatenate([d['x'][d['keep']]for d in b])
    scores,steps=predictions(x,y,initial,True)
    assert scores.shape==(len(HEADS),len(initial))
    scores[-1]-=np.log(y.mean()/(1.-y.mean()))
    start=0;report=[]
    for r,h in zip(pack['Test'],b):
        with np.load(clk.name(r,OUT))as z:
            n=z['position'];idx=z['index'];control=z['stream'];a=z['probability']
        np.testing.assert_array_equal(np.flatnonzero(h['keep']),idx)
        np.testing.assert_array_equal(np.bincount(h['j'][idx]),n)
        stream=scores[:,start:start+len(idx)];start+=len(idx)
        np.testing.assert_allclose(stream[0],control,rtol=2.e-10,atol=2.e-10)
        m=h['m'][idx];choices=[]
        j=0
        for t,k in enumerate(n):
            assert k>=3
            e=stream[:,j:j+k,None]*m[None,j:j+k]
            q=split_max(e.cumsum(1)[:,2:,:])
            np.testing.assert_array_equal(q[0,[0,-1]],a[:,0,t])
            choices.append(q);j+=k
        d=np.concatenate(choices,axis=1)
        assert d.shape==(len(HEADS),n.sum()-2*len(n),m.shape[1])
        save(path(r),heads=HEADS,decisions=d,stream=stream,index=idx,count=n)
        report.append(dict(panel=g,condition=r['condition'],files=1,commands=len(n),
            training=len(y),held=len(idx),steps=steps,clock=d.shape[1],
            equal_prior=float(y.mean()),max_diff=float(np.max(abs(control-stream[0])))))
    assert start==len(initial)
    return report


def stamp(g):
    return dict(panel=g,**digest([path(a)for a in tasks(g)]))


def prepare(panels):
    transfer=panels=='I'
    assert transfer or panels==clk.PANELS
    ref='S762/eeg_seal'if transfer else 'S761/seal'
    u=pd.read_csv(ROOT/f'results/{ref}.csv').set_index('panel')
    for g in panels:assert seal(g)==u.loc[g].to_dict()
    clk.check(panels)
    jobs=groups(panels)
    with ProcessPoolExecutor(3)as pool:
        x=pd.DataFrame([r for q in pool.map(train_one,jobs)for r in q])
    r=x.groupby(['panel','condition'],as_index=False).agg(dict(files='sum',commands='sum',held='sum',
                clock='sum',max_diff='max',steps='max',training=['min','max'],equal_prior=['min','max']))
    r.columns=['panel','condition','files','commands','held','clock','max_diff','max_steps','training_min',
               'training_max','positive_min','positive_max']
    if not transfer:assert r.commands.sum()==5478
    suffix='_I'if transfer else ''
    tab(764,'fits'+suffix,r.to_dict('records'));tab(764,'seal'+suffix,[stamp(g)for g in panels])
    print(len(jobs),'training sets',int(r.commands.sum()),int(r.clock.sum()),int(r.held.sum()),r.max_diff.max())


if __name__=='__main__':prepare('I'if 'I'in sys.argv else clk.PANELS)
