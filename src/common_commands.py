"""S462. A single calibrated, participant-held test of hidden schedule information.

Models see candidate membership for voting after waveform scoring only. No
physical clock is supplied to the empirical models. The noise generator and
quality-control counts have access to time, never to true labels.
"""
import sys,gc
import numpy as np
import pandas as pd
from first_order import BASE,tab
from command_traces import load,TAGS
from marker_inference import adjust
from terminal_observers import density
from frozen_schedule import erp_cache,nested_erp
from appliance_eeg import fit_logit,interval,hit
from composition_scores import sign_test
from rotation_decomposition import save

OUT=BASE/'s462out'
PRIMARY=['schedule','gain','replay']

def aggregate(A,x):
    q=np.einsum('nek,ne->nk',A,x,optimize=True)
    return q-q.mean(1,keepdims=True)

def score(train_gaps,train_labels,features,roster):
    # Incoming edge indicator and outgoing overlap, separately measured.
    z=aggregate(roster,features[:,:,0])
    lk=density(train_gaps,train_labels,features[:,:,1])
    d=aggregate(roster,lk)
    return np.stack([z,d],axis=-1)

def features(a,tr,te,post):
    x=a.C[:,0,:,1]
    L=np.full((len(tr),a.k,2),np.nan)
    for f in np.unique(a.fold[tr]):
        ref=tr[a.fold[tr]!=f]
        v=np.flatnonzero(a.fold[tr]==f)
        vv=tr[v]
        assert not set(a.people[ref])&set(a.people[vv])
        L[v]=score(x[ref],a.Y[ref],a.C[vv,0],a.membership[vv])
    R=[score(x[tr],a.Y[tr],a.C[te,j],a.membership[te])for j in range(3)]
    e=aggregate(a.membership[tr],post[tr])/10
    h=aggregate(a.membership[te],post[te])/10
    D=np.concatenate([L,e[:,:,None]],axis=2)
    V=[np.concatenate([q,h[:,:,None]],axis=2)for q in R]
    scale=np.sqrt(np.mean(D**2,axis=(0,1)))
    scale[scale==0]=1.
    assert np.isfinite(D).all()
    return D/scale,[b/scale for b in V],scale

def train(a,cache,k):
    if k<5:
        tr=np.flatnonzero(a.fold!=k);te=np.flatnonzero(a.fold==k)
        assert len(te)>0 and not set(a.people[tr])&set(a.people[te])
    else:
        tr=np.arange(len(a.y));te=tr
    P=nested_erp(a.X,a.fold,cache,None if k==5 else k)
    D,R,scale=features(a,tr,te,P)
    y=a.y[tr]
    head=fit_logit(D[:,:,:2],y)
    joint=fit_logit(D,y)
    w0=fit_logit(D[:,:,:1],y)[0]
    w1=fit_logit(D[:,:,1:2],y)[0]
    result=dict(eeg=R[0][:,:,2],incoming=R[0][:,:,0]*w0,outgoing=R[0][:,:,1]*w1,
                chance=np.zeros_like(R[0][:,:,2]),neutral=R[0][:,:,2]*joint[2],
                origin_raw=R[0][:,:,0],lag_raw=R[0][:,:,1])
    for value,name in zip(R,['real','clock','disjoint']):
        result['schedule_'+name]=value[:,:,:2]@head
        result['joint_'+name]=value@joint
        # Integrating the two event terms over all candidate assignments is
        # constant per candidate since all membership counts equal ten.
        np.testing.assert_allclose(value[:,:,:2].sum(1),0,atol=5.e-8,rtol=0)
    coeff=dict(origin=head[0],outgoing=head[1],joint_origin=joint[0],
               joint_outgoing=joint[1],joint_erp=joint[2],single_origin=w0,single_outgoing=w1)
    return te,result,coeff,scale

def transferred(target):
    with np.load(OUT/'LCD_source.npz')as s:
        x=score(s['X'],s['Y'],target.C[:,0],target.membership)
        return (x/s['s'])@s['w']

def run(tag):
    a=load(tag)
    assert np.all(a.membership.sum(axis=1)==10)
    assert len(a.y)=={'LCD':1796,'BS':420,'PC':240,'VR':240}[tag]
    print(tag,a.X.shape,a.C.shape,flush=True)
    cache=erp_cache(a.X,a.Y,a.fold)
    scores={};params=[]
    for k in range(5):
        te,part,w,s=train(a,cache,k)
        for label,b in part.items():scores.setdefault(label,np.full((len(a.y),a.k),np.nan))[te]=b
        params.append(dict(tag=tag,fold=k,people=len(set(a.people[te])),n=len(te),**w))
    if tag=='LCD':
        # Full-source fits are never scored on their own training rows.
        _,_,w,s=train(a,cache,5)
        save(OUT/'LCD_source.npz',X=a.C[:,0,:,1],Y=a.Y,w=np.array([w['origin'],w['outgoing']]),s=s[:2])
    if tag=='BS':scores['from_LCD']=transferred(a)
    assert all(np.isfinite(x).all()for x in scores.values())
    save(OUT/(tag+'.npz'),**scores,fold=a.fold,person=a.people,y=a.y)
    pd.DataFrame(params).to_csv(OUT/(tag+'_weights.csv'),index=False)
    qa=[]
    for m,h in enumerate(['observed','clock','disjoint']):
        H=a.C[:,m]
        qa.append(dict(tag=tag,mode=h,commands=len(H),events=H[:,:,0].size,roots=H[:,:,0].sum(),
           no_successor=(H[:,:,1]==0).sum(),input_difference=np.sum(H[:,:,0]!=a.C[:,0,:,0]),
           lag_difference=np.sum(H[:,:,1]!=a.C[:,0,:,1]),nonregular_roster=int(np.sum(a.membership.sum(1)!=10))))
    pd.DataFrame(qa).to_csv(OUT/(tag+'_qc.csv'),index=False)
    print(tag,{r:round(hit(s,a.y).mean(),5)for r,s in scores.items()},flush=True)

def report():
    rows=[];eff=[];check=[];weights=[];qc=[]
    for tag in TAGS:
        with np.load(OUT/(tag+'.npz'))as t:f=dict(t)
        y=f.pop('y');who=f.pop('person');h=f.pop('fold')
        w=pd.read_csv(OUT/(tag+'_weights.csv'))
        qc.append(pd.read_csv(OUT/(tag+'_qc.csv')))
        weights.append(w)
        z=pd.DataFrame({k:hit(v,y)for k,v in f.items()})
        # One observation per person. Stratify LCD bootstrap by appliance.
        b=z.groupby(who).mean()
        strata=np.array([p.split('_')[0]for p in b.index])
        rng=np.random.default_rng(462)
        B=np.column_stack([rng.choice(np.flatnonzero(strata==g),(10000,np.sum(strata==g)))
                           for g in sorted(set(strata))])
        meta=dict(tag=tag,k=f['eeg'].shape[1],n=len(y),people=len(b))
        for name,p in b.items():
            rows.append(dict(**meta,model=name,micro=z[name].mean(),hits=z[name].sum(),**interval(p.to_numpy(),B)))
        for l,r,c in [('schedule_real','chance','schedule'),('joint_real','eeg','gain'),
               ('joint_clock','joint_disjoint','replay'),('joint_real','joint_clock','real_minus_clock'),
               ('incoming','chance','input'),('outgoing','chance','output'),('neutral','eeg','neutral')]:
            v=(b[l]-b[r]).to_numpy();pos,neg,p=sign_test(v)
            eff.append(dict(**meta,contrast=c,pos=pos,neg=neg,p=p,**interval(v,B)))
        check.append(dict(**meta,minimum_erp=w.joint_erp.min(),neutral_changed=int(np.sum(abs(z.neutral-z.eeg)>1e-10)),
                disjoint_changed=int(np.sum(abs(z.joint_disjoint-z.eeg)>1e-10)),
                timing_changed=int(np.sum(abs(z.joint_clock-z.joint_real)>1e-10))))
    P=[e for e in eff if e['contrast']in PRIMARY]
    assert len(P)==12
    for r,x in zip(P,adjust([v['p']for v in P])):r['holm']=x
    for key,f in [('accuracy',rows),('changes',eff),('primary',P),('checks',check),
                  ('inputs',pd.concat(qc)),('weights',pd.concat(weights))]:tab(462,key,f)
    print(pd.DataFrame(rows).pivot(index='tag',columns='model',values='estimate').round(4).to_string())

if __name__=='__main__':
    for name in sys.argv[1:]:
        if name=='report':report()
        else:run(name);gc.collect()
