"""S414. Matched assignment of personal calibrations with fixed test recordings."""
import sys
import numpy as np
import pandas as pd
from first_order import BASE,LCD,tab
from held_appliance import pool
from appliance_eeg import crossflash,collect,bins,flat,candidate_models,route,hit,bits,center
from implicit_joint import projections,standardized
from lag_designs import arrays
from script_transfer import adjust

OUT=BASE/'s414out'


def run(g,retain=False):
    OUT.mkdir(exist_ok=True)
    z=arrays(g)
    raw=collect(g,['key','person','phase','frame','cue','digits','flash'])
    # Keep the full-precision features, avoid simultaneous large temporary arrays.
    x=np.concatenate([flat(bins(raw.flash[j:j+80],'post'))for j in range(0,len(raw.flash),80)])
    del raw.flash
    idx={(a,int(b)):i for i,(a,b)in enumerate(zip(z['key'],z['num']))if z['view'][i]=='real'}
    take=np.array([idx[key,int(num)]for key,num in zip(raw.key,raw.frame)])
    assert np.array_equal(z['cue'][take],raw.cue)
    who=sorted(set(raw.person[raw.phase=='Q'])&set(raw.person[raw.phase!='Q']))
    query=np.isin(raw.person,who)&(raw.phase=='Q')
    fr=pool('LCD')[0]
    with np.load(BASE/'s412features/LCD.npz')as a:
        p=a['view']=='shift'
        assert np.array_equal(a['trial'][p],np.arange(len(fr)))
        shift={f.stream:F for f,F in zip(fr,a['X'][p])}
    state=dict(real=projections(z['X'][take[query]]),shift=projections(np.stack([shift[u]for u in raw.key[query]])))
    rows=[];checks=[];kept=[]
    recipient=raw.person[query]
    yq=raw.cue[query]
    dq=raw.digits[query]
    with np.load(BASE/'s397out'/(g+'.npz'))as a:old=dict(a)
    for person in who:
        own=recipient==person
        tr=(raw.person==person)&(raw.phase!='Q')
        y=raw.cue[tr];d=raw.digits[tr]
        rng=np.random.default_rng(37800+100*LCD.index(g)+int(person))
        fold=rng.permutation(len(y))%5
        m,u=crossflash(x[tr],d==y[:,None],x[query],fold)
        a,ix=route(m,d,4);b,jx=route(u,dq,4)
        pred,_,_=candidate_models(a,ix,y,b,jx,4)
        out={key:pred[key]for key in ('eeg','order','joint')}
        out['explicit']=out.pop('joint')
        out['first']=np.eye(4)[dq[:,0]]
        _,es=standardized(a.mean(1)[...,None])
        test=center(b.mean(1))/es.item()
        with np.load(BASE/'s378out'/g/('%02d.npz'%person))as ctrl:
            assert np.array_equal(ctrl['key'],raw.key[query][own])
            err=max(np.max(abs(pred[key][own]-ctrl[key+'_10']))for key in ('order','joint','eeg'))
            assert err<1.e-6,err
        errors=[err]
        for key in ('empirical','frozen','odd','even'):
            prefix=str(person)+'_'+key+'_'
            w,s,h=[old[prefix+f]for f in ['w','s','h']]
            W=state['real'][key]/s
            out[key]=W@h
            out['joint_'+key]=test*w[0]+W@w[1:]
            out['shift_'+key]=test*w[0]+(state['shift'][key]/s)@w[1:]
            for model,suffix in [(key,'lag'),('joint_'+key,'joint'),('eeg','eeg')]:
                delta=abs(old[prefix+'real_'+suffix]-out[model][own]).max()
                assert delta<1e-6,delta
                errors.append(delta)
        checks.append(dict(g=g,person=person,error=max(errors),calibration=len(y),tests=own.sum()))
        if retain:
            keys=['eeg','explicit','joint_empirical','joint_frozen','joint_odd','joint_even']
            kept.append(np.stack([hit(out[key],yq)for key in keys],axis=-1))
        for stat,func in [('accuracy',hit),('loss',bits)]:
            scores={v:func(r,yq)for v,r in out.items()if v!='first'or stat=='accuracy'}
            for key in ('explicit','joint_empirical','joint_frozen','joint_odd','joint_even'):
                scores['gain_'+key]=scores[key]-scores['eeg']
                if key.startswith('joint_'):
                    scores['phase_'+key]=scores[key]-scores[key.replace('joint_','shift_')]
            for q in who:
                qix=recipient==q
                rows.append(dict(g=g,source=person,recipient=q,stat=stat,blocks=qix.sum(),train=len(y),
                    **{key:value[qix].mean()for key,value in scores.items()}))
    d=pd.DataFrame(rows)
    if retain:
        pd.testing.assert_frame_equal(d,pd.read_csv(OUT/(g+'.csv')),rtol=1.e-9,atol=1.e-9)
        folder=BASE/'s417out'
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder/(g+'.npz'),hit=np.stack(kept),source=who,recipient=recipient,keys=keys)
        return
    pd.DataFrame(checks).to_csv(OUT/(g+'-checks.csv'),index=False)
    d.to_csv(OUT/(g+'.csv'),index=False)
    print(g,len(who),query.sum(),max(x['error']for x in checks),flush=True)


def estimate(A):
    n=A.shape[0]
    assert A.shape[:2]==(n,n)
    self_score=A[np.arange(n),np.arange(n)].mean(0)
    other=(A.sum((0,1))/n-self_score)/(n-1)
    return np.stack([self_score,other,self_score-other])


def jack(A):
    """A person deleted both as a training source and as an evaluation recipient."""
    n=len(A)
    mu=estimate(A)
    leave=np.stack([estimate(np.delete(np.delete(A,i,0),i,1))for i in range(n)])
    assert np.max(abs(leave.mean(0)-mu))<1.e-8
    variance=(n-1)/n*((leave-mu)**2).sum(0)
    return mu,variance


def shuffled(A,seed,m=19999):
    """Reassign each source's owner in the whole pairing table, without replacement."""
    rng=np.random.default_rng(seed)
    n=len(A)
    p=np.argsort(rng.random((m,n)),axis=1)
    return ((A[np.arange(n),p].mean(1)-A.mean((0,1)))*n/(n-1))


def summary():
    d=pd.concat([pd.read_csv(OUT/(g+'.csv'))for g in LCD])
    checks=pd.concat([pd.read_csv(OUT/(g+'-checks.csv'))for g in LCD])
    tab(414,'checks',checks.groupby('g').agg(people=('person','size'),max_error=('error','max'),
        queries=('tests','sum'),calibrations=('calibration','sum')).reset_index())
    rows=[];ratio=[]
    for stat,r in d.groupby('stat'):
        cols=[c for c in r.columns[6:]if r[c].notna().all()]
        V={}
        for g,h in r.groupby('g'):
            q=h.sort_values(['source','recipient'])
            n=q.source.nunique()
            assert len(q)==n*n and not q.duplicated(['source','recipient']).any()
            A=q[cols].to_numpy().reshape(n,n,-1)
            mu,var=jack(A)
            perm=shuffled(A,41400+LCD.index(g))
            V[g]=n,mu,var,perm
        for g in [*LCD,'LCD']:
            groups=LCD if g=='LCD'else [g]
            size=sum(V[b][0]for b in groups)
            mu,var,perm=[sum(V[b][j]*(V[b][0]/size)**(2 if j==2 else 1)for b in groups)for j in (1,2,3)]
            for i,key in enumerate(cols):
                s=mu[:,i];se=np.sqrt(var[:,i])
                rows.append(dict(g=g,people=size,stat=stat,method=key,own=s[0],other=s[1],difference=s[2],
                    paired_se=se[2],low=s[2]-1.96*se[2],high=s[2]+1.96*se[2],
                    random_p=(1+(abs(perm[:,i])>=abs(s[2])-1e-10).sum())/(1+len(perm))))
                if stat=='accuracy'and key.startswith('gain_'):
                    b=mu[:2,cols.index('eeg')]
                    ratio.append(dict(g=g,model=key,own_fraction=s[0]/(1-b[0]),other_fraction=s[1]/(1-b[1])))
    for r,h in zip(rows,adjust([x['random_p']for x in rows])):r['holm']=h
    tab(414,'match',rows);tab(414,'errors',ratio)
    print(pd.DataFrame(rows).query("g=='LCD' and stat=='accuracy'").round(5)[['method','own','other','difference','low','high','random_p','holm']].to_string(index=False))


if __name__=='__main__':
    for a in sys.argv[1:]:
        if a=='summary':summary()
        else:run(a)
