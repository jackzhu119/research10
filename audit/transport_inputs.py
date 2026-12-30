"""S672. Reuse sealed calibration scores and role tables across two recordings.
Deployment target: a whole unseen command from the SAME participant/session.
"""
import sys
import numpy as np
import pandas as pd
from phase_transfer import SRC,LOCK,CONFIG,check,digest,BASE,ROOT,save,tab
from stratified_advance import loss,exact
from negative_likelihood import winner

PRE=BASE/'s672pre'
REC={'eye':(623,sorted(set(range(1,32))-{1}),[1]),
     'won':(624,sorted(set(range(1,56))-{4}),[8,9,10,11])}
ALL=[(g,i)for g,(_,people,_)in REC.items()for i in people]


def file(folder,g,i):
    return folder/f'{g}_{i:03d}.npz'


def verify_input(g):
    nom,people,visits=REC[g]
    for folder,stage in [('input','input'),('scoring','labels')]:
        check(BASE/f's{nom}views'/folder,nom,'view',stage)
    check(SRC/(g+'.npz'),648,'panel',g)
    check(LOCK/(g+'.npz'),660,'panel',g)
    with np.load(SRC/(g+'.npz'))as a:
        assert list(np.unique(a['person']))==people
        assert list(np.unique(a['phase']))==visits


def inputs(g,i):
    n,k,R,U=CONFIG[g]
    nom,people,visits=REC[g]
    assert i in people
    with np.load(SRC/(g+'.npz'))as a:
        w=np.flatnonzero(a['person']==i)
        w=w[np.lexsort((a['position'][w],a['phase'][w]))]
        design=a['design'][w]
        target=a['target'][w].astype(int)
        role=design[np.arange(len(w)),:,target].astype(int)
        run=a['phase'][w];pos=a['position'][w]
        np.testing.assert_array_equal(pos,np.arange(len(w)))
        assert design.shape==(U*len(visits),n*R,36) and np.isin(design,[0,1]).all()
        assert (design.reshape(-1,n,36).sum(1)==k).all()
        assert np.array_equal(run,np.repeat(visits,U))
        ref=a['eeg'][w]
    with np.load(LOCK/(g+'.npz'))as a:
        assert (a['person'][w]==i).all()
        raw=a['margin'][w]
    np.testing.assert_allclose(winner((raw[:,None,:]@design)[:,0]),ref,rtol=0,atol=1e-10)
    assert np.isfinite(raw).all()and (role.reshape(-1,n).sum(1)==k).all()
    b=BASE/f's{nom}views'
    data=[]
    for v in visits:
        ff=f'{g}_{i:03d}_{v:02d}.npz'
        with np.load(b/'input'/ff)as z:
            hold=~z['train']
            assert hold.sum()==U
            np.testing.assert_array_equal(design[run==v],z['design'][hold])
            x=z['local'][hold]
            assert x.shape==(U,n*R,96)and np.isfinite(x).all()
            data.append(x)
        with np.load(b/'scoring'/ff)as z:
            np.testing.assert_array_equal(z['answer'],target[run==v])
    x=np.concatenate(data).reshape(-1,12,8).transpose(0,2,1).copy()
    for axis in (1,2):np.testing.assert_allclose(x.mean(axis),0,atol=1e-8,rtol=0)
    assert role.size==len(x)
    return x,role,raw,np.repeat(run,n*R)


def advance(g,i):
    x,y,raw,run=inputs(g,i)
    n,k,R,_=CONFIG[g]
    design=exact(n,k,R,len(y))
    den=design['positives']*design['negatives']
    whole=loss(y.ravel(),raw.ravel())
    internal=loss(y.reshape(-1,n),raw.reshape(-1,n))
    r=dict(**design,fixed=1-whole/den,baseline_cross_deficit=(whole-internal)/den,
           fixed_increment=design['cross_loss_fraction']*(whole-internal)/den)
    save(file(PRE,g,i),**r)
    return r


def files(folder,g):
    return [file(folder,g,i)for i in REC[g][1]]


def confirm(folder,record):
    a=pd.read_csv(ROOT/f'results/S672/{record}.csv').set_index('panel')
    for g in REC:
        v=digest(files(folder,g))
        assert a.loc[g,list(v)].to_dict()==v


def main():
    rows=[]
    for g in REC:
        verify_input(g)
        t=pd.DataFrame([advance(g,i)for i in REC[g][1]])
        rows.append(dict(panel=g,people=len(t),commands=t.commands.sum(),events=t.positives.sum()+t.negatives.sum(),
            comparisons=t.held_pairs.sum(),**{k:t[k].mean()for k in
            ['session_auc','command_auc','fraction_forced','cross_loss_fraction','fixed','baseline_cross_deficit','fixed_increment']},
            **digest(files(PRE,g))))
    tab(672,'advance',rows)
    confirm(PRE,'advance')


if __name__=='__main__':main()
