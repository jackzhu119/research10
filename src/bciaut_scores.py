"""BCIAUT. Official calibration-only physiological scores and a separate split stress."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from bciaut_blind import JOBS,name,check,graphs,reference,OUT as PRIOR,VIEWS,digest,PHASES
from won_blind import log_odds
from prompt_calibration import calibrate
from rotation_decomposition import save
from overlap_exclusion import query_edges

OUT=BASE/'s552out'
MODES=['whole','shared','independent','permuted']
SPLITS=['official','event','purged','component']
METHODS=['eeg']+[f'{m}_{s}'for m in MODES for s in ['direct','joint']]


def contact(train_roles,train_edges,query_pairs,n):
    """Only training roles are available. Edges are remapped to local indices."""
    flags=query_edges(train_roles,train_edges,query_pairs,n)
    safe=~flags[:,1]
    i,j=train_edges.T
    train_hit=np.zeros(len(train_roles),bool)
    train_hit[i[train_roles[j]]]=True;train_hit[j[train_roles[i]]]=True
    beta=log_odds(train_roles,~train_hit)if train_hit.any()and not train_hit.all()else 0.
    return safe,beta


def predict(y,tr,te,links):
    assert not (tr&te).any()
    i,j=links[:,:2].T
    a=tr[i]&tr[j];b=tr[i]&te[j];c=te[i]&tr[j]
    train=np.cumsum(tr)-1
    query=np.cumsum(te)-1
    e=np.column_stack((train[i[a]],train[j[a]]))
    q=np.column_stack((train[np.r_[i[b],j[c]]],query[np.r_[j[b],i[c]]]))
    return contact(y[tr],e,q,int(te.sum()))


def folds(gap,parts,split,links):
    calibration=np.arange(len(parts))<gap
    i,j=links[:,:2].T
    if split=='official':
        yield calibration,~calibration
        return
    for k in np.unique(parts[~calibration]):
        test=(~calibration)&(parts==k)
        train=(~calibration)&~test
        if split=='purged':
            train[i[test[j]]]=False;train[j[test[i]]]=False
        yield train,test


def inputs(p,v):
    f=name(p,v)
    calls,part=graphs(f)
    with np.load(PRIOR/'splits'/f)as a:event=np.r_[a['train_event'],a['test_event']]
    roles=[reference(f,h)['y']for h in PHASES]
    y=np.concatenate(roles)
    assert len(part)==len(y)==len(event)
    splits=dict(official=np.zeros_like(event),event=event,purged=event,component=part)
    return y,len(roles[0]),calls,splits


def run_one(job):
    p,v=job
    f=name(p,v)
    y,gap,calls,splits=inputs(p,v)
    with np.load(VIEWS/f)as a:
        w,error=calibrate(a['train_x'],y[:gap])
        s=a['test_x']@w
        diff=np.max(np.abs(s-a['test_control']@w))
        alt,_=calibrate(a['train_control'],y[:gap])
        other=a['test_control']@alt
        np.testing.assert_allclose(other,s,rtol=1.e-10,atol=1.e-10)
    result=dict(w=w,err=error,bin_error=diff,refit_error=np.max(np.abs(s-other)))
    for split,part in splits.items():
        votes=np.full((len(y),len(METHODS)),np.nan)
        votes[gap:,0]=s
        beta=[];kept=[]
        for tr,te in folds(gap,part,split,calls['whole']['edges']):
            assert not tr[te].any() and not te[:gap].any()
            h=[]
            for j,m in enumerate(MODES):
                links=calls[m]['edges']
                safe,b=predict(y,tr,te,links)
                inverted=y.copy();inverted[te]=~inverted[te]
                z,q=predict(inverted,tr,te,links)
                assert np.array_equal(safe,z)and q==b
                votes[te,1+2*j]=safe
                votes[te,2+2*j]=votes[te,0]+(safe.astype(int)-1)*b
                h.append(b)
            beta.append(h)
            kept.append([tr.sum(),te.sum()])
        assert np.isfinite(votes[gap:]).all()
        result[split]=votes[gap:]
        result[split+'_beta']=np.array(beta)
        result[split+'_rows']=np.array(kept)
    save(OUT/'scores'/f,**result)


def run(pilot=False):
    if not pilot:check()
    with ProcessPoolExecutor(3)as pool:
        for j,_ in enumerate(pool.map(run_one,JOBS[:7]if pilot else JOBS),1):
            if j%21==0:print('scores',j,flush=True)
    if not pilot:
        q=digest(list((OUT/'scores').glob('*.npz')))
        assert q['files']==105
        tab(552,'seal',[q]);print(q)


if __name__=='__main__':run('pilot'in sys.argv)
