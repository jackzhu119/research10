"""S475. Matched EEGNet, timing and jointly calibrated candidate scores.
Cattan has 12 grouped evidence values giving 36 valid alternatives. Lee
has K directly competing commands. All inter-epoch features are explicit
add-ons. They do not belong to the independent neural predictions.
"""
from types import SimpleNamespace
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,LCD,tab
from independent_net import TAGS,DEVS,SOURCE,permutation,SEEDS,state_path
from neural_folds import OUT
from display_augmentation import intervals,pairwise,raw
from command_traces import HOME,load
from common_commands import score
from appliance_eeg import interval,idx,fit_logit,bits
from composition_scores import sign_test
from marker_inference import adjust
from bci_audit import top
from rotation_decomposition import save
from cyclic_check import stratum

def exposures(tag):
    with np.load(SOURCE/(tag+'.npz'))as v:
        p,h,y=v['person'],v['fold'],v['y']
    if tag in DEVS:
        a=load(tag)
        a.D,a.end=intervals(a,tag)
        np.testing.assert_array_equal([tag+'_%02d'%n for n in p],a.people)
        a.J=np.arange(len(y))
    else:
        from held_appliance import pool
        frames,u,t,fold=pool(tag)
        np.testing.assert_array_equal(p,u);np.testing.assert_array_equal(y,t)
        np.testing.assert_array_equal(h,fold)
        first=np.array([f.digits[0]-1 for f in frames])
        J=permutation(tag)
        groups=LCD if tag=='LCD'else ['BS']
        bank=[]
        for code in groups:
            with np.load(HOME/(code+'.npz'))as v:bank.append(dict(v))
        def cat(k):return np.concatenate([b[k]for b in bank])[J]
        np.testing.assert_array_equal(cat('Y'),y)
        C=cat('ctrl');id=cat('code')
        k=4 if tag=='LCD'else 6
        membership=np.eye(k,dtype=bool)[id]
        Y=membership[np.arange(len(y)),:,y]
        a=SimpleNamespace(name=tag,explicit=np.eye(k)[first]-1./k,
             J=J,k=k,fold=h,people=p,Y=Y,y=y,C=C,membership=membership)
    np.testing.assert_array_equal(h,a.fold);np.testing.assert_array_equal(y,a.y)
    assert (a.membership.sum(1)==10).all()
    a.people=p
    return a

def views(a,tr,test,mode=0):
    if set(a.people[tr])&set(a.people[test]):raise ValueError('not out of person')
    if a.name in DEVS:return raw(a,tr,test,a.D,a.end,mode)
    g=score(a.C[tr,0,:,1],a.Y[tr],a.C[test,mode],a.membership[test])
    if mode:return g
    return np.concatenate([a.explicit[test,:,None],g],axis=2)

def nested(a,k):
    te=a.fold==k
    u=np.full((len(te),a.k,4 if a.name in DEVS else 3),np.nan)
    for j in range(5):
        v=a.fold==j
        u[v]=views(a,~te&~v,v)
    assert np.isfinite(u).all()
    return u,[views(a,~te,te,i)for i in [1,2]]

def calibrate(T,S,E,y,te):
    """Last two context fields are roots and visible successor lag evidence.
    Only predictions not influenced by either excluded fold enter calibration.
    """
    tr=~te
    X=np.concatenate([T,E[:,:,None]],axis=2)
    scale=np.sqrt((X[tr]**2).mean((0,1)))
    scale[scale==0]=1.
    X/=scale
    if not np.isfinite(X).all():raise ValueError('invalid features')
    p=X.shape[2]-1
    views={'explicit':list(range(p-2)),'hidden':[p-2,p-1]}
    out=dict(eeg=E[te])
    out['calibrated']=X[te][:,:,[p]]@fit_logit(X[tr][:,:,[p]],y[tr])
    params=[]
    for name,cols in views.items():
        for with_net in (False,True):
            h=cols+[p] if with_net else cols
            w=fit_logit(X[tr][:,:,h],y[tr])
            key=('joint_'if with_net else '')+name
            out[key]=X[te][:,:,h]@w
            v=np.zeros(p+1);v[h]=w
            params.append(dict(model=key,first=v[0]if p==3 else '',
                  interior=v[0]if p==4 else '',terminal=v[1]if p==4 else '',
                  origin=v[p-2],lag=v[p-1],neural=v[p]))
            if not with_net:continue
            add=(X[te][:,:,cols]@w[:-1]).mean(1,keepdims=True)
            out[key+'_neutral']=X[te][:,:,p]*w[-1]+add
            if name=='hidden':
                for tag,q in zip(['same_clock','disjoint'],S):
                    out[tag]=q/scale[cols]@w[:-1]+X[te][:,:,p]*w[-1]
    return out,params

def independent(tag):
    with np.load(SOURCE/(tag+'.npz'))as v:
        n,k=v['label'].shape;f=v['fold']
    bank=np.zeros((len(SEEDS),n,k))
    for i,seed in enumerate(SEEDS):
        for j in range(5):
            with np.load(state_path(tag,seed,j,'real'))as z:
                np.testing.assert_array_equal(np.flatnonzero(f==j),z['holdout'])
                bank[i,f==j]=z['real']
    return bank.mean(0)

def parity(a,P):
    with np.load(BASE/'s462out'/(a.name+'.npz'))as v:
        ref=v['schedule_real'][a.J]
        np.testing.assert_array_equal(a.y,v['y'][a.J])
        np.testing.assert_array_equal(a.fold,v['fold'][a.J])
        np.testing.assert_array_equal(top(ref),top(P['hidden']))
    if a.name in DEVS:
        with np.load(BASE/'s466out'/(a.name+'.npz'))as v:
            for name,k in [('explicit','clock12'),('hidden','hidden')]:
                np.testing.assert_array_equal(top(P[name]),top(v[k]))
    return float(np.max(np.abs(ref-P['hidden'])))

def run(tag):
    a=exposures(tag)
    with np.load(OUT/(tag+'_nested.npz'))as x:
        E=x['evidence']
        for field,v in [('person',a.people),('y',a.y),('fold',a.fold)]:
            np.testing.assert_array_equal(x[field],v)
    unmodified=independent(tag)
    np.testing.assert_array_equal(E[a.fold,np.arange(len(a.y))],unmodified)
    P={};coefs=[]
    for k in range(5):
        te=a.fold==k
        B=pairwise(E[k])if tag in DEVS else E[k]-E[k].mean(1,keepdims=True)
        T,S=nested(a,k)
        A,W=calibrate(T,S,B,a.y,te)
        for key,x in A.items():P.setdefault(key,np.full((len(a.y),a.k),np.nan))[te]=x
        for v in W:coefs.append(dict(tag=tag,outer=k,**v))
    assert all(np.isfinite(x).all()for x in P.values())
    error=parity(a,P)
    observed=pd.read_csv(ROOT/'results/S472/accuracy.csv')
    row,=observed[(observed.tag==tag)&(observed.arm=='real')].itertuples()
    hit=top(P['eeg'])[np.arange(len(a.y)),a.y]
    assert abs(hit.sum()-row.hits)<1e-10
    assert abs(pd.Series(hit).groupby(a.people).mean().mean()-row.estimate)<1e-10
    save(OUT/(tag+'_stack.npz'),y=a.y,person=a.people,fold=a.fold,**P)
    return coefs,dict(tag=tag,people=len(set(a.people)),decisions=len(a.y),neural_hits=hit.sum(),
       baseline_top_diffs=0,schedule_top_diffs=0,max_hidden_difference=error)

def report():
    primary=[];effects=[];scores=[];traces=[]
    for tag in TAGS:
        with np.load(OUT/(tag+'_stack.npz'))as z:r=dict(z)
        y=r.pop('y');people=r.pop('person');f=r.pop('fold')
        P={k:top(x)for k,x in r.items()}
        hits=pd.DataFrame({k:x[np.arange(len(y)),y]for k,x in P.items()})
        loss=pd.DataFrame({k:bits(x,y)for k,x in r.items()if k!='eeg'})
        A=hits.groupby(people).mean();B=loss.groupby(people).mean()
        I=idx(tag,[stratum(w,tag)for w in A.index],seed=475)
        meta=dict(tag=tag,n=len(y),people=len(A),k=P['eeg'].shape[1])
        for k,v in A.items():
            scores.append(dict(**meta,model=k,hits=hits[k].sum(),ties=(P[k].max(1)<1).sum(),
                   bits=B[k].mean()if k in B else '',**interval(v.to_numpy(),I)))
        tests=[('joint_explicit','eeg'),('joint_hidden','eeg'),('joint_explicit','explicit'),
            ('joint_hidden','hidden'),('joint_hidden','same_clock'),('same_clock','disjoint'),
            ('joint_hidden_neutral','eeg'),('joint_explicit_neutral','eeg'),('calibrated','eeg')]
        for i,(k,q)in enumerate(tests):
            delta=(A[k]-A[q]).to_numpy();pos,neg,p=sign_test(delta)
            v=dict(**meta,left=k,right=q,pos=pos,neg=neg,p=p,**interval(delta,I))
            if i<2:primary.append(v.copy())
            effects.append(v)
            improve=hits[k]>hits[q];lose=hits[k]<hits[q]
            changed=np.any(P[k]!=P[q],axis=1)
            traces.append(dict(**meta,left=k,right=q,changed=changed.sum(),improved=improve.sum(),
                lost=lose.sum(),other=changed.sum()-improve.sum()-lose.sum(),
                bits_saved=(B['calibrated'if q=='eeg'else q]-B[k]).mean()))
    assert len(primary)==8
    for x,p in zip(primary,adjust([x['p']for x in primary])):x['holm']=p
    for name,rows in [('primary',primary),('effects',effects),('accuracy',scores),('changes',traces)]:tab(475,name,rows)
    print(pd.DataFrame(scores).pivot(index='tag',columns='model',values='estimate').round(4).to_string())
    print(pd.DataFrame(primary).round(6).to_string(index=False))

def main():
    weights=[];checks=[]
    for tag in TAGS:
        w,q=run(tag)
        checks.append(q);weights.extend(w)
    tab(475,'weights',weights);tab(475,'checks',checks)
    report()
if __name__=='__main__':main()
