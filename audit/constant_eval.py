"""Paired same-visit interventions motivated by recorded S667 masks.
S668 tests start after 40 labeled examples and use the same future commands.
"""
import sys,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from scipy.linalg import helmert
from constant_source import (BASE,ROOT,PHYS,FAULTS,PANELS,MOTOR,trials,roster,aggregate,save,
                             signal,target,measured,tab)
from known_loss import complete,matrices,physical_views
from power_state import HEADS,Fitted,PowerState
from paired_benefit import utility,ledger
from power_report import family,paired,summaries
from rest_compare import auc

OUT=BASE/'s668test'
CHECK=BASE/'s668utility'
ARMS=('intact','flat','average','spline','mean','conditional','refit')


def files(panel,source):
    return [source/(k+'.npz')for k in trials(panel)]


def check_source(panel):
    s=pd.read_csv(ROOT/'results/S668/seal.csv').set_index('panel').loc[panel]
    assert {k:s[k]for k in ('files','size','sha256')}==aggregate(files(panel,PHYS))
    return s


def predict(k):
    with np.load(PHYS/(k+'.npz'))as z:
        data=z['raw']
        assert z['sites'].tolist()==MOTOR
    x=measured(data,helmert(7))
    q,_=signal(k)
    # Only the first forty labels are passed to fitting.
    y=target(k)[:40]
    if len(y)!=40 or set(y)!={0,1}:raise ValueError('Incomplete label bank')
    v=[];errors=[];checks=[]
    for miss in FAULTS:
        keep,T,J=matrices(miss)
        raw,flat=physical_views(data,miss)
        c=complete(q,raw[40:],miss)
        np.testing.assert_allclose(measured(x,T),raw,atol=2.e-10,rtol=0)
        group=[]
        for head in HEADS:
            model=Fitted(x[:40],y,q,head)
            refit=Fitted(raw[:40],y,measured(q,T),head)
            values={'intact':model.score(x[40:]),'refit':refit.score(raw[40:]),'flat':model.score(flat)}
            values['flat']=values['flat'][40:]
            for h in ('average','spline','mean','conditional'):values[h]=model.score(c[h])
            if head=='csp'and len(miss)==1:
                for res,op in [(1,'conditional'),(0,'mean')]:
                    a=model.head.compile(q,int(miss[0]),bool(res))
                    s=PowerState.unpack(a.sites,a.compact()).score(raw[40:],a.sites)
                    errors.append(np.max(abs(s-values[op])))
                    checks.append(np.sum((s>0)!=(values[op]>0)))
            group.append([values[h]for h in ARMS])
        v.append(group)
    v=np.array(v)
    assert np.isfinite(v).all() and v.shape==(2,2,len(ARMS),len(x)-40)
    np.testing.assert_array_equal(v[0,:,0],v[1,:,0])
    assert max(errors)<1.e-7 and sum(checks)==0
    save(OUT/(k+'.npz'),heads=HEADS,sites=MOTOR,methods=ARMS,scores=v,errors=errors,flips=checks)
    return len(x)-40,max(errors),sum(checks)


def design(panel):
    expected=check_source(panel)
    good=[];positions=[]
    for j,visits in enumerate(roster(panel)):
        bad=False
        for k in visits:
            with np.load(PHYS/(k+'.npz'))as f:bad=bad or f['zero'].any()
        if not bad:good.extend(visits);positions.extend([j]*len(visits))
    assert len(set(positions))==expected['analyzable']
    return good,positions


def lock(panel):
    keys,_=design(panel)
    q=[predict(k)for k in keys]
    return dict(panel=panel,sessions=len(keys),queries=sum(a for a,_,_ in q),worst=max(b for _,b,_ in q),
                flips=sum(c for _,_,c in q),**aggregate([OUT/(k+'.npz')for k in keys]))


def score(panel):
    keys,people=design(panel)
    old=pd.read_csv(ROOT/'results/S668/split.csv').set_index('panel').loc[panel]
    assert aggregate([OUT/(k+'.npz')for k in keys])=={k:old[k]for k in ('files','size','sha256')}
    results=[]
    for k,i in zip(keys,people):
        y=target(k)[40:]
        with np.load(OUT/(k+'.npz'))as f:
            s=f['scores']
            assert tuple(f['methods'])==ARMS and tuple(f['heads'])==HEADS
        assert len(y)==s.shape[-1]and set(y)=={0,1}
        for j,mask in enumerate(FAULTS):
            for u,head in enumerate(HEADS):
                v=s[j,u]
                vals=utility(y,v[0]>0,v>0)
                vals['auc']=auc(y,v)
                for a,name in enumerate(ARMS):
                    results.append(dict(owner=i,pattern='-'.join(MOTOR[b]for b in mask),head=head,
                          method=name,commands=len(y),**{h:r[a]for h,r in vals.items()}))
    d=pd.DataFrame(results)
    save(CHECK/(panel+'.npz'),owner=d.owner,pattern=np.asarray(d.pattern,str),head=np.asarray(d['head'],str),
         method=np.asarray(d.method,str),keys=np.asarray(d.columns[4:],str),values=d.iloc[:,4:].values)
    main=[];effects=[];book=[];levels=[]
    for (pattern,head),r in d.groupby(['pattern','head']):
        a=r.groupby(['method','owner']).mean(numeric_only=True).reset_index()
        def table(k):return a[a.method==k].set_index('owner').sort_index()
        cond=table('conditional')
        common=dict(panel=panel,pattern=pattern,model=head,n_person=len(cond),queries=int(old.queries))
        for op in ARMS:
            comp=table(op)
            assert cond.index.equals(comp.index)
            levels.append(dict(**common,method=op,**{c:comp[c].mean()for c in ['agreement','ba','lower','auc']},
                  **{c:int(r[r.method==op][c].sum())for c in ['corrected_count','spoiled_count','flips']}))
            if op=='conditional':continue
            def pair(f):return (cond[f].values,comp[f].values)
            terms=ledger(pair('ba'),pair('aligned_correct'),pair('aligned_wrong'))
            book.append(dict(**common,reference=op,**{m:v.mean()for m,v in terms.items()}))
            for f in ['agreement','ba','auc','lower']:
                x,y=pair(f);z=x-y
                row=dict(**common,reference=op,metric=f,conditional=x.mean(),control=y.mean())
                effects.append(dict(**row,**summaries(z,668)))
                if op in ['spline','refit']and f=='ba':main.append(dict(**row,**paired(z,668)))
    return main,levels,effects,book


if __name__=='__main__':
    if sys.argv[1]=='lock':
        with ProcessPoolExecutor(3)as ex:
            tab(668,'split',list(ex.map(lock,PANELS)))
    elif sys.argv[1]=='score':
        v=[score(p)for p in PANELS]
        x=[[r for q in w for r in q]for w in zip(*v)]
        assert len(x[0])==24
        family(668,x[0])
        for k,t in zip(['levels','effects','contribution'],x[1:]):tab(668,k,t)
    else:raise ValueError()
