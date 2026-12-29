"""S606-607. No task sample is used to construct a loss-ready state."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from functools import lru_cache
import json
import pandas as pd
import numpy as np
from transport_blind import (sets,ROOT,BASE,tab,heads,digest,CHECK,VIEWS,PAST,ROOT2,save)
from rest_mdm import (MOTOR,FULL,subset,measured,interpolate,score,shift,Conditional,normalize)
from mi_replay import Head,Replay

DEST=BASE/'s606out'
TAGS=['base','1','2','cho','dreyer','graz']
PRIMARY=['PhysioNet1_MI','Lee1_test','Dreyer1_MI']
METHODS=['quiet','spline','refit','refit_paired','unshifted','keep']
OPS=['pairs','pairs_spline']


@lru_cache(None)
def load_head(n):
    h=BASE/'s592model'/f'model{n}.npz'
    t=pd.read_csv(ROOT/'results/S592/weights.csv').set_index('channels')
    assert digest(h)==t.loc[n,'sha']
    return Head.load(h)


def all_cases():
    return [a for t in TAGS for a in sets(t)]


def each(k):
    f=VIEWS/'inputs'/(k+'.npz')
    assert digest(f)==json.loads((CHECK/(k+'.json')).read_text())['inputs']
    with np.load(f,allow_pickle=False)as z:
        quiet=z['rest']
        task=z['task']
        assert np.array_equal(z['ordinal'],np.arange(len(task))+1)
    p=subset(FULL,MOTOR)
    ref=measured(quiet,p)
    h=load_head(7)
    # Entire state depends only on the first, independent quiet segment.
    state=Replay.prepare(h,ref,ref)
    wide=Replay.prepare(load_head(14),quiet)
    H=heads()
    x=measured(task,p)
    keep=state.activate().scores(x)
    full=wide.activate().scores(task)
    sx=state.activate().scores(ref)
    u=dict(keep=keep.mean(0),wide=full.mean(0),zero=(full+wide.bias[:,None]).mean(0),
           seven_zero=(keep+state.bias[:,None]).mean(0))
    out={label:[] for label in METHODS if label!='keep'}
    delta=[];old_err=0
    for j,ch in enumerate(MOTOR):
        a=state.activate(ch)
        P=subset(MOTOR,a.names)
        c=measured(ref,P)
        obs=measured(x,P)
        quiet_score=a.scores(obs)
        old=Conditional.from_reference(P,ref.mean(0))
        def old_score(m):
            return h.raw(normalize(old.lift(m)))-state.bias[:,None]
        raw=old_score(obs)
        b=(old_score(c)-sx).mean(1)
        np.testing.assert_allclose(quiet_score,raw-b[:,None],atol=1.e-9,rtol=0)
        delta.append(abs((a.scores(c)-sx).mean(1)).max())
        q=interpolate(j,'spline')
        def spline(z):return h.raw(measured(z,q))
        def refit(z):return score(z,H[ch+'_inverse'],H[ch+'_scale'])
        t=refit(c);m=refit(obs)
        out['quiet'].append(quiet_score.mean(0))
        out['unshifted'].append(raw.mean(0))
        out['spline'].append((spline(obs)-(spline(c)-sx).mean(1)[:,None]).mean(0))
        out['refit'].append((m-shift(t)[:,None]).mean(0))
        out['refit_paired'].append((m-(t-sx).mean(1)[:,None]).mean(0))
    u.update({label:np.stack(v)for label,v in out.items()})
    # Cross-check only, no input from the task-history models into these scores.
    with np.load(PAST/(k+'.npz'),allow_pickle=False)as past:
        for ch,a1,a2 in [(ch,a1,a2)for ch in MOTOR for a1,a2 in [('refit','refit'),('conditional','unshifted')]]:
            d=past[ch+'_'+a1].mean(0)-u[a2][MOTOR.index(ch),20:]
            old_err=max(old_err,abs(d).max())
        np.testing.assert_allclose(u['wide'],(past['full']-past['full_rest'][:,None]).mean(0),atol=1.e-9)
        np.testing.assert_allclose(u['keep'],(past['intact']-past['intact_rest'][:,None]).mean(0),atol=1.e-9)
    assert max(delta)<1.e-10 and old_err<2.e-9
    assert all(np.isfinite(z).all()for z in u.values())
    dest=DEST/(k+'.npz')
    save(dest,**u)
    return digest(dest),len(task),max(delta),old_err


def verify():
    t=pd.read_csv(ROOT/'results/S606/seal.csv').set_index('dataset')
    for name,keys in all_cases():
        r=t.loc[name]
        assert r.n==len(keys) and r.seal==sha256(''.join(digest(DEST/(k+'.npz'))for k in keys).encode()).hexdigest()
        yield name,keys


def seal():
    rows=[]
    with ProcessPoolExecutor(3)as pool:
        for name,keys in all_cases():
            u=list(pool.map(each,keys))
            rows.append(dict(dataset=name,n=len(keys),trials=sum(n[1]for n in u),
                  seal=sha256(''.join(v[0]for v in u).encode()).hexdigest(),
                  quiet_residual=max(x[2]for x in u),legacy_residual=max(x[3]for x in u)))
            print(name,rows[-1]['trials'],flush=True)
    tab(606,'seal',rows)
    assert sum(len(k)for _,k in verify())==369


if __name__=='__main__':seal()
