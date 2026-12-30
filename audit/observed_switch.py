"""S677: case accounting on recorded ADC saturation. No claims about cause."""
import sys
import numpy as np,pandas as pd
from check_precue import (BASE,ROOT,ALERT,AR,RAW,TS,sha,table,blocks,filekey,json,save,tab,digest)
from observed_replay import (RESULT,NAMES,signal,target,signals,physical,moment,Fitted,HEADS,complete,matrices,measured,MOTOR)
from personal_quiet import hand_stats

OUT=BASE/'s677response'
METHODS=['as_is','refit','conditional','spline']
PATTERNS=[(2,),(2,3)]


def verify():
    rows=table()
    rows=rows[rows.kind=='data'].to_dict('records')
    assert digest([ALERT/(filekey(r)+'.npz')for r in rows])==pd.read_csv(ROOT/'results/S669/seal.csv').iloc[0].to_dict()
    assert digest(list(AR.glob('*.npz')))==pd.read_csv(ROOT/'results/S667/seal.csv').iloc[0].to_dict()
    assert digest(list(RESULT.glob('*.npz')))==pd.read_csv(ROOT/'results/S667/predictions.csv').iloc[0].to_dict()
    keys=[filekey(r)for r in rows if r['panel']==2 and r['i']>1]
    hits=[];total=0;affected=0;trig=0
    for k in keys:
        with np.load(ALERT/(k+'.npz'))as a,np.load(AR/(k+'.npz'))as b:
            flag=a['pre']!=0
            active=b['constant']
            assert not flag[:40].any() and not active[:40].any()
            if flag.any()or active.any():hits.append(k)
            total+=len(flag)-40
            trig+=flag.any(1).sum();affected+=active.any(1).sum()
    assert len(keys)==150 and len(hits)==2 and total==23991 and (trig,affected)==(156,157)
    return hits,total


def freeze(k):
    p=RAW/(k+'.npz')
    meta=json.loads((TS/'meta'/(k+'.json')).read_text())
    assert sha(p)==meta['digital']
    with np.load(p)as z:
        assert z['sites'].tolist()==MOTOR
        v=physical(z['data'],z['scale'],z['zero'])
    pre=blocks(k,'before')
    with np.load(ALERT/(k+'.npz'))as a:
        np.testing.assert_array_equal(pre,a['pre'])
    q,_=signal(k)
    w,fs=signals(v,1000)
    x=moment(w[...,5*fs//2:])
    with np.load(RESULT/(k+'.npz'))as z:
        train=z['training']
        np.testing.assert_array_equal(train,np.arange(40))
        old=z['scores'];labels=z['names'].tolist();heads=z['models'].tolist()
        prior=z['observed']
    y=target(k)[train]
    # No task signal from the unavailable lead in a fallback calculation.
    answers=[];replay=[];err=0.
    for h in HEADS:
        m=Fitted(x[:40],y,q,h)
        baseline=m.score(x[40:])
        models=[]
        for pattern in PATTERNS:
            keep,T,_=matrices(pattern)
            vv,_=signals(v[:,keep,:],1000)
            u=moment(vv[...,5*fs//2:])
            np.testing.assert_allclose(u,measured(x,T),atol=2.e-9,rtol=0)
            r=Fitted(u[:40],y,measured(q,T),h)
            c=complete(q,u[40:],pattern)
            models.append(np.stack([baseline,r.score(u[40:]),m.score(c['conditional']),m.score(c['spline'])]))
        ans=np.tile(baseline,(4,1))
        for j,mask in enumerate(pre[40:]!=0):
            actual=tuple(map(int,np.flatnonzero(mask)))
            if actual:ans[:,j]=models[PATTERNS.index(actual)][:,j]
        # Only for assessment of the missed onset, use S667 status on the
        # evaluation interval itself. It does not change any earlier decision.
        with np.load(AR/(k+'.npz'))as a:active=a['constant'][40:]
        where=np.flatnonzero(active.any(1))
        np.testing.assert_array_equal(where+40,prior)
        after=np.tile(baseline,(4,1))
        for j in where:
            pattern=tuple(map(int,np.flatnonzero(active[j])))
            after[:,j]=models[PATTERNS.index(pattern)][:,j]
        for op in ('as_is','spline','conditional'):
            value=after[METHODS.index(op),where]
            orig=old[heads.index(h),labels.index(op)]
            assert np.array_equal(value>0,orig>0)
            err=max(err,np.max(abs(value-orig)))
        answers.append(ans);replay.append(after)
    assert err<1.e-7
    tags=np.unique(active[where],axis=0)
    assert len(tags)==1
    assert np.all(~(pre[40:]!=0)|active)
    pattern='-'.join(np.array(MOTOR)[tags[0]])
    save(OUT/(k+'.npz'),observed=where,flag=pre[40:],early=answers,after=replay,
                methods=METHODS,heads=HEADS,pattern=pattern)
    return err


def lock():
    hits,n=verify()
    err=max(freeze(k)for k in hits)
    tab(677,'seal',[dict(records=150,held_windows=n,sessions_switched=len(hits),
                         max_old_error=err,**digest(list(OUT.glob('*.npz'))))])


def report():
    hits,n=verify()
    r=pd.read_csv(ROOT/'results/S677/seal.csv').iloc[0]
    s=digest(list(OUT.glob('*.npz')))
    assert s==r[list(s)].to_dict()
    out=[];acc=[]
    for k in hits:
        y=target(k)[40:]
        with np.load(OUT/(k+'.npz'))as a:
            assert list(a['heads'])==list(HEADS)and list(a['methods'])==METHODS
            active=a['observed'];p=a['pattern'].item()
            flags=(a['flag']!=0).any(1)
            for h,kind in enumerate(HEADS):
                base=a['early'][h,0]>0
                for j,op in enumerate(METHODS):
                    early=a['early'][h,j]>0
                    late=a['after'][h,j]>0
                    assert np.array_equal(early[~flags],base[~flags])
                    assert np.array_equal(early[flags],late[flags])
                    for part,ix in [('affected',active),('after40',np.arange(len(y)))]:
                        pos=early[ix]==y[ix];ref=base[ix]==y[ix];gold=late[ix]==y[ix]
                        s=hand_stats(y[ix],early[ix])
                        out.append(dict(pattern=p,head=kind,method=op,scope=part,
                          trials=len(ix),alarms=flags[ix].sum(),first_seen=int(flags[active[0]]),
                          first_correct=int(early[active[0]]==y[active[0]]),
                          correct=pos.sum(),as_is=ref.sum(),ba=s['ba'],left=s['left'],right=s['right'],
                          recovered=(pos&~ref).sum(),spoiled=(~pos&ref).sum(),delta=pos.sum()-ref.sum(),
                          oracle_correct=gold.sum()))
                    acc.append(dict(head=kind,method=op,active=len(active),flags=flags.sum(),
                            changes=(early!=base).sum(),net=(early==y).sum()-(base==y).sum()))
    a=pd.DataFrame(acc).groupby(['head','method']).sum().reset_index()
    a['total_held']=n
    a['delta_all']=a.net/n
    assert (a.active==157).all()and (a['flags']==156).all()
    tab(677,'cases',out);tab(677,'impact',a)


if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    elif sys.argv[1]=='read':report()
    else:raise ValueError()
