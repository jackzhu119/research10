"""S660. Fixed-count forecasts over six prior panels with external calibrations."""
import sys,numpy as np,pandas as pd
from phase_advance import CONFIG,balanced
from rotation_decomposition import save
from first_order import BASE,ROOT,tab
from typing_packets import digest
from negative_likelihood import winner
from impact_value import stats
from fold_exposure import probe,pairs,summarize,combine

SRC=BASE/'s648same'
LOCK=BASE/'s660lock'
READ=BASE/'s660read'


def check(path,n,field=None,key=None):
    a=pd.read_csv(ROOT/f'results/S{n}/seal.csv')
    if field is not None:a=a[a[field]==key]
    assert len(a)==1
    r=a.iloc[0][['files','size','sha256']].to_dict()
    v=digest(list(path.glob('*.npz'))if path.is_dir()else[path])
    assert r==v,(n,key,r,v)


def freeze(g):
    path=SRC/(g+'.npz')
    check(path,648,'panel',g)
    n,k,R,U=CONFIG[g]
    s=pd.read_csv(ROOT/'results/S660/advance.csv').set_index('panel').loc[g]
    for field,x in balanced(n,k,R,U).items():np.testing.assert_allclose(s[field],x,atol=1.e-11)
    # Only grouping and candidate tables; no scoring keys, answers or earlier accuracies.
    with np.load(path)as q:
        a,person,visit,position=[q[j]for j in ['design','person','phase','position']]
    assert np.isin(a,[0,1]).all()and a.shape==(len(person),n*R,36)
    assert (a.reshape(-1,n,36).sum(1)==k).all()
    out=np.zeros(a.shape[:2]);fold=np.full(a.shape[:2],-1)
    file=np.full(len(a),-1)
    keys=np.unique(np.stack([person,visit],axis=1),axis=0)
    if g in ('won','eye'):
        nom=624 if g=='won'else 623
        pred=BASE/f's{nom}pred'
        check(pred,nom,'view','all_candidates')
        ref=pd.read_csv(ROOT/'results/S637/seal.csv').set_index('panel')
        assert digest(list((BASE/'s637groups').glob(g+'_*.npz')))==ref.loc[g].to_dict()
    else:
        pred=BASE/'s605direct'
        ref=pd.read_csv(ROOT/'results/S644/seal.csv').set_index('panel')
        assert digest(list((BASE/'s644matched').glob(g+'_*.npz')))==ref.loc[g].to_dict()
    for j,(i,v)in enumerate(keys):
        where=np.flatnonzero((person==i)&(visit==v))
        where=where[np.argsort(position[where])]
        assert len(where)==U and np.all(np.diff(position[where])==1)
        if g in ('won','eye'):
            name=f'{g}_{i:03d}_{v:02d}.npz'
            with np.load(BASE/f's{nom}views/input'/name)as z:
                original=z['design'][~z['train']]
            p=BASE/'s637groups'/name
            order=np.broadcast_to(np.arange(R*n),(U,R*n))
        else:
            name=f'{g}_{i}_{v}.npz'
            p=BASE/'s644matched'/name
            with np.load(BASE/'s601out/packs'/name)as z:
                tick=z['tick']
                order=np.argsort(tick,axis=1)
                assert (np.diff(np.sort(tick,axis=1),axis=1)>0).all()
                original=z['table'][np.arange(U)[:,None],order]
        assert np.array_equal(a[where],original)
        with np.load(p)as z:fl=z['fold'].reshape(U,n*R)
        assert (np.bincount(fl.ravel())==U*n*R//5).all()
        with np.load(pred/name)as z:score=z['scores']
        fold[where]=np.take_along_axis(fl,order,axis=1)
        out[where]=np.take_along_axis(score,order,axis=1)
        file[where]=j
    assert (file>=0).all()and np.isfinite(out).all()and np.min(fold)==0 and np.max(fold)==4
    f=LOCK/(g+'.npz')
    save(f,margin=out,fold=fold,person=person,source_id=file)
    return dict(panel=g,people=len(np.unique(person)),commands=len(a),cycles=len(a)*R,events=out.size,
        all_candidates=36,**digest([f]))


def link(g):
    n,k,R,U=CONFIG[g]
    law=balanced(n,k,R,U)
    p=LOCK/(g+'.npz');check(p,660,'panel',g)
    with np.load(p)as a:raw=a['margin'];fold=a['fold'];person=a['person']
    source=SRC/(g+'.npz')
    check(source,648,'panel',g)
    with np.load(source)as t:
        # Verify that chronological reindexing of all inputs preserves earlier EEG predictions.
        score=(raw[:,None,:]@t['design'])[:,0]
        np.testing.assert_allclose(winner(score),t['eeg'],atol=1.e-10,rtol=0)
        y=t['design'][np.arange(len(raw)),:,t['target']].astype(int)
    assert (y.reshape(-1,n).sum(1)==k).all()
    groups=np.arange(y.size).reshape(y.shape)
    u,v,bad=probe(y.ravel(),groups,fold.ravel(),n,k,check=True)
    q=u.reshape(y.shape);hard=v.reshape(y.shape)
    assert not bad and not np.any((hard!=0)&((hard>0)!=y))
    blocked=np.broadcast_to(np.arange(len(y))[:,None]%5,y.shape)
    uu,vv,bad=probe(y.ravel(),groups,blocked.ravel(),n,k)
    assert np.all(uu==k/n)and not np.any(vv) and not bad
    names,r=pairs(y,fold,n,dict(eeg=raw,quota=q,hard=hard,joint=combine(raw,hard),protected=uu.reshape(y.shape)))
    np.testing.assert_array_equal(r[:,1,1],r[:,1,4])
    np.testing.assert_array_equal(r[:,1,2]*2,r[:,1,0])
    np.testing.assert_array_equal(r[:,0,5]*2,r[:,0,0])
    rows=[]
    for i in np.unique(person):
        s=person==i
        x=summarize(names,r[s])
        pred=law['cross_loss_fraction']*(r[s,3,0]-r[s,3,1]).sum()/r[s,2,0].sum()
        rows.append(dict(**x,increment=x['joint']-x['eeg'],advance=pred,forced=(hard[s]!=0).mean()))
    t=pd.DataFrame(rows)
    save(READ/(g+'.npz'),columns=names,by_character=r,fields=t.columns.to_numpy(dtype=str),values=t.values)
    result=dict(panel=g,people=len(t),commands=len(y),events=y.size,pairs=t.pairs.sum(),
        quota=t.quota.mean(),EEG=t.eeg.mean(),joint=t.joint.mean(),increment=t.increment.mean(),
        cycle_quota=t.cycle_quota.mean(),cycle_EEG=t.cycle_eeg.mean(),cycle_joint=t.cycle_joint.mean(),
        protected=t.protected.mean(),forced=int((hard!=0).sum()),wrong=0)
    detail=[]
    for m,o,b in [('quota',t.quota,law['command_auc']),('hard',t.hard,law['command_force_only_auc']),
                  ('forced',t.forced,law['fraction_forced']),('increment',t.increment,t.advance)]:
        z=stats(o-b,660)
        detail.append(dict(panel=g,measure=m,observed=o.mean(),predicted=np.mean(b),error=z['mean'],
                    lo=z['lo'],hi=z['hi'],mae=np.mean(abs(o-b))))
    return result,detail


if __name__=='__main__':
    if sys.argv[1]=='freeze':
        x=[freeze(g)for g in CONFIG]
        assert sum(a['commands']for a in x)==6816
        tab(660,'seal',x)
    elif sys.argv[1]=='link':
        x=[link(g)for g in CONFIG]
        tab(660,'transport',[a for a,b in x]);tab(660,'diagnostic',[row for a,b in x for row in b])
    else:raise ValueError()
