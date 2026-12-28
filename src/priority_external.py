"""Transport BciPy calibration design, including >1 priority copy per letter."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from first_order import ROOT,BASE,tab
from matrix_views import CB,SCP,META,load,available,name,seal
from rotation_decomposition import save
from typing_packets import digest
from prompt_calibration import calibrate
from priority_assignment import first_pair

OUT=BASE/'s567out'
HELD=[p for p,_,_ in available(CB)if p!=1]
DRAWS=16384


def groups_of(p,tag='display'):
    return load(tag,name(CB,p,1,'cal'))


def sample(sets,K,copies,flags,permutation,fallback,absent):
    """Exchangeable priorities without replacement, sorted within identity."""
    R,L=flags.shape
    assert sets.shape[0]==L
    j=np.arange(R)
    rank=np.argsort(permutation,axis=1).reshape(R,copies,K).transpose(0,2,1)
    rank.sort(axis=-1)
    limit=K*copies
    rank=np.pad(rank,((0,0),(0,0),(0,1)),constant_values=limit)
    top=np.zeros((R,K),int)
    last=np.full(R,-1)
    out=np.empty((R,L),np.int16)
    for t,options in enumerate(sets):
        other=np.setdiff1d(np.arange(K),options,assume_unique=True)
        priorities=rank[j[:,None],options,top[:,options]]
        priorities[last[:,None]==options]=limit
        pos=priorities.argmin(1)
        consume=flags[:,t]&(priorities[j,pos]!=limit)
        picked=options[np.where(consume,pos,fallback[:,t])]
        top[j[consume],picked[consume]]+=1
        last=np.where(flags[:,t],picked,other[absent[:,t]])
        out[:,t]=np.where(flags[:,t],picked,-1)
    return out


def draws(sets,K,copies,n,absent,seed,known=None,reference=False):
    L,m=sets.shape
    rng=np.random.default_rng(seed)
    flags=rng.permuted(np.broadcast_to(np.arange(L),(n,L)),axis=1)>=absent
    if known is not None:flags=np.broadcast_to(known,flags.shape)
    perm=rng.permuted(np.broadcast_to(np.arange(K*copies),(n,K*copies)),axis=1)
    fb=rng.integers(m,size=(n,L))
    ex=rng.integers(K-m,size=(n,L))
    out=sample(sets,K,copies,flags,perm,fb,ex)
    if reference:
        slow=np.full_like(out,-1)
        for i in range(n):
            q=list(perm[i]%K)
            last=-1
            for h,row in enumerate(sets):
                if not flags[i,h]:
                    last=sorted(set(range(K))-set(row))[ex[i,h]]
                    continue
                chosen=next((c for c in q if c in row and c!=last),None)
                if chosen is not None:q.remove(chosen)
                else:chosen=row[fb[i,h]]
                slow[i,h]=last=chosen
        np.testing.assert_array_equal(out,slow)
    return out


def history(sets,roles):
    """Per-inquiry rank of immediate set carry-over, including tied first."""
    prev=np.empty_like(sets)
    prev[0]=-1;prev[1:]=sets[:-1]
    k=np.sum((sets[:,:,None]==prev[:,None,:]).any(2),axis=1)
    m=sets.shape[1]
    keep=(roles[:,:,None]==prev).any(-1)
    pos=roles>=0
    return .5+.5*((m*keep-k)*pos).sum(1)/((m-1)*pos.sum(1))


def metric(score,y):
    """One marked item and m-1 alternatives in each marked inquiry."""
    keep=y.any(1)
    v=score[keep]
    good=y[keep]
    assert np.all(good.sum(1)==1)
    target=v[good][:,None]
    win=(target>v)+.5*(target==v)
    auc=(win.sum(1)-.5)/(v.shape[1]-1)
    rate=(target[:,0]==v.max(1))/(target==v).sum(1)
    return np.array([auc.mean(),rate.mean()])


def forecast(g,p):
    samples=draws(g,28,3,DRAWS,10,[567,p])
    tally=(samples[:,:,None]==g).sum(0)
    assert np.array_equal(tally.sum(1),(samples!=-1).sum(0))
    return tally,samples


def one(p):
    key=name(CB,p,1,'cal')
    raw=groups_of(p)['code'].reshape(100,10).astype(int)
    g=np.sort(raw,axis=1)
    assert (np.diff(g)>0).all()
    tally,sim=forecast(g,p)
    order=np.argsort(np.argsort(raw,axis=1),axis=1)
    # No order within an inquiry enters the predictor. Remap to raw rows at output.
    cnt=np.take_along_axis(tally,order,axis=1)
    tau=np.log(cnt+.5)
    save(OUT/'queue'/key,tally=tally,count=cnt,g=g,prior=tau,simulation=history(g,sim))
    return p


def linear(p):
    key=name(CB,p,1,'cal')
    x=groups_of(p,'wave')['x']; t=groups_of(p,'onset')['t']
    y=groups_of(p,'role')['y']
    folds=np.repeat(np.arange(5),200)
    score=np.empty(len(x))
    errors=[]
    for f in range(5):
        train=folds!=f
        assert np.min(np.abs(t[train,None]-t[None,~train]))>=360
        w,e=calibrate(x[train],y[train])
        score[~train]=x[~train]@w
        errors.append(e)
    with np.load(OUT/'queue'/key)as z:prior=z['prior']
    save(OUT/'model'/key,eeg=score.reshape(100,10),joint=score.reshape(100,10)+prior,
         check=np.array(errors),folds=folds)
    return p


def test():
    tests=[]
    for h,(K,m,L,u,copies) in enumerate([(28,10,100,10,3),(28,14,55,5,1),(7,4,25,6,2),(6,5,37,4,4)]):
        rng=np.random.default_rng([567,1,h])
        g=np.sort(rng.random((L,K)).argsort(1)[:,:m],axis=1)
        a=draws(g,K,copies,128,u,[567,2,h],reference=True)
        np.testing.assert_array_equal((a==-1).sum(1),np.full(128,u))
        b=draws(g[:L//2],K,copies,128,0,[567,3,h],reference=True)
        tests.append(dict(symbols=K,display=m,length=L,copies=copies,
            compared=a.size+b.size,max_discrepancy=0))
    from itertools import permutations
    for c in (1,2,3):
        g=np.array([[0,1],[1,2]])
        # All distinct orders of first occurrences are equiprobable for any positive copy count.
        perm=np.array([list(x)+list(range(3,3*c))for x in permutations(range(3))])
        z=np.zeros((6,2),int)
        a=sample(g,3,c,np.ones_like(z,bool),perm,z,z)
        p,q=first_pair(2,2,1)
        np.testing.assert_allclose((a[:,1]==1).mean(),p,atol=1.e-14)
    return tests


def stamp():
    return [dict(type=k,**digest([OUT/k/name(CB,p,1,'cal')for p in HELD]))for k in ['queue','model']]


def run():
    seal(CB,True)
    cfg=json.loads((META/SCP/'sourcedata/bcipy_metadata/parameters.json').read_bytes())
    assert [str(cfg[k]['value'])for k in ['stim_order','target_positions','nontarget_inquiries','stim_length','stim_number']]==['random','distributed','10','10','100']
    tab(567,'validation',test())
    assert len(HELD)==20
    with ProcessPoolExecutor(3)as pool:
        assert list(pool.map(one,HELD))==HELD
        assert list(pool.map(linear,HELD))==HELD
    s=stamp();tab(567,'seal',s)
    print(s)


if __name__=='__main__':run()
