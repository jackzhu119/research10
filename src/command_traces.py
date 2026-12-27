"""S462. Independently generate EEG and graph views for different command alphabets."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
from first_order import BASE,LCD,load_records,blocks
from appliance_eeg import collect,bins,flat
from epoch_reassembly import overlaps
from marker_inference import read
from relative_times import MODES,OFFSETS,relations
from censored_gaps import successor,HOME as NODES
from independent_clock import OUT as CHECK
from rotation_decomposition import save

HOME=BASE/'s462features'
TAGS=['LCD','BS','PC','VR']

def node(G):
    return np.stack([(G.sum(0)==0).astype(int),successor(G)],axis=-1)

def extract_lee(g):
    # Exact order is used only for the separate replay and agreement audit.
    raw=collect(g,['key','person','wave','digits','cue'],'s379features')
    actual=load_records(BASE/'s281')
    known={f'{u.stream}-{u.number}':u for u in blocks(actual,g,'Q')}
    out=HOME/(g+'.npz')
    if out.exists():return
    trace=[]
    for j,key in enumerate(raw.key):
        x=raw.wave[j]
        G=node(overlaps(x))
        f=known[key];t=np.array(f.ticks);t-=t.min()
        rng=np.random.default_rng([462,LCD.index(g)if g in LCD else 3,j])
        signal=rng.normal(size=t[-1]+x.shape[1])
        w=signal[t[:,None]+np.arange(x.shape[1])]
        w=(w-w[:,:100].mean(1,keepdims=True)).astype(np.float32)
        d=rng.normal(size=w.shape).astype(np.float32)
        trace.append((G,w,d))
    row=collect(g,['key','order'],'s379features')
    assert np.array_equal(row.key,raw.key)
    bank=[]
    for j,key in enumerate(raw.key):
        p=row.order[j]
        f=known[key];orig=raw.digits[j]
        assert np.array_equal(np.asarray(f.digits)[p],orig)and raw.cue[j]==f.cue
        a,x,d=trace[j]
        bank.append(np.stack([a,node(overlaps(x[p])),node(overlaps(d[p]))]))
    save(out,key=raw.key,code=raw.digits-1,ctrl=np.stack(bank),who=raw.person,Y=raw.cue-1)

def extract_display(dev):
    # Supply the previously measured signs (no test timestamps). Noise uses
    # the same continuous random sequence as S458, before any labels are read.
    _,m,z=read('vr')
    bank=[]
    for person in range(2,22):
        with np.load(CHECK/'clock'/(dev+'_%02d.npz'%person))as x:D=x['dt']
        with np.load(NODES/dev/('%02d.npz'%person))as y:L=y['lag']
        for j,dt in enumerate(D):
            a=np.stack([(L[j,MODES.index('reverse')]==0).astype(int),L[j,MODES.index('sign')]],axis=-1)
            rng=np.random.default_rng([458,person,1 if dev=='PC'else 2,j])
            t=np.r_[0,dt[:-1].cumsum()]
            w=len(OFFSETS)
            full=rng.normal(size=(t[-1]+w,16))
            white=full[t[:,None]+np.arange(w)]
            separate=rng.normal(size=white.shape)
            p=rng.permutation(12)
            b=node(relations(white[p]))[p.argsort()]
            c=node(relations(separate[p]))[p.argsort()]
            np.testing.assert_array_equal(b[:,1],L[j,MODES.index('noise')])
            bank.append(np.stack([a,b,c]))
    I=np.flatnonzero((m.phase==dev)&(m.person!=1))
    assert np.array_equal(m.person.to_numpy()[I],np.repeat(np.arange(2,22),60))
    # identity needed for vote routing; no graph can consume it
    codes=z['clean'][I].reshape(-1,60)
    y=z['labels'][I].reshape(-1,60)
    K=np.sort(codes[y].reshape(-1,10),axis=1)
    assert np.all(K[:,:5]==K[:,:1])and np.all(K[:,5:]==K[:,5:6])
    ans=6*K[:,0]+K[:,5]-6
    a=np.stack(bank).transpose(0,2,1,3).reshape(-1,60,3,2)
    shuffle=np.random.default_rng([462,1 if dev=='PC'else 2]).random(codes.shape).argsort(1)
    codes=np.take_along_axis(codes,shuffle,axis=1)
    X=np.take_along_axis(z['post'][I].reshape(len(codes),60,-1),shuffle[:,:,None],axis=1)
    a=np.take_along_axis(a,shuffle[:,:,None,None],axis=1)
    save(HOME/(dev+'.npz'),who=m.person.to_numpy()[I][::5],X=X,Y=ans,
          ctrl=a.transpose(0,2,1,3),code=codes)

def from_lee(g):
    with np.load(HOME/(g+'.npz'))as z:d=dict(z)
    # Route each real epoch to the same shuffled event as its graph features.
    r=collect(g,['key','frame','person','phase','flash','digits','cue'])
    q=np.flatnonzero(r.phase=='Q')
    lookup={f'{r.key[i]}-{r.frame[i]}':i for i in q}
    assert len(lookup)==len(d['key'])
    i=np.array([lookup[j]for j in d['key']])
    a=collect(g,['key','order'],'s379features')
    assert np.array_equal(a.key,d['key'])
    np.testing.assert_array_equal(np.take_along_axis(r.digits[i],a.order,axis=1),d['code'])
    np.testing.assert_array_equal(r.cue[i],d['Y'])
    np.testing.assert_array_equal(r.person[i],d['who'])
    v=flat(bins(r.flash[i],'post')).astype(np.float32)
    d['X']=np.take_along_axis(v,a.order[:,:,None],axis=1)
    return d

def load(tag):
    if tag in ['PC','VR']:
        with np.load(HOME/(tag+'.npz'))as a:bank=[dict(a)]
        labels=[tag];k=36
    else:
        labels=LCD if tag=='LCD'else ('BS',)
        bank=[from_lee(g)for g in labels]
        k=4 if tag=='LCD'else 6
    def cat(key):return np.concatenate([u[key]for u in bank])
    f=[];p=[]
    for name,a in zip(labels,bank):
        _,j=np.unique(a['who'],return_inverse=True)
        f.append(j%5);p.append(np.array([name+'_%02d'%v for v in a['who']]))
    ID=cat('code');y=cat('Y')
    if k==36:
        roster=((ID[:,:,None]==(np.arange(36)//6))|(ID[:,:,None]==(6+np.arange(36)%6)))
    else:roster=np.eye(k,dtype=bool)[ID]
    assert np.all(roster.sum(1)==10)
    actual=roster[np.arange(len(ID)),:,y]
    assert actual.shape==ID.shape
    return SimpleNamespace(name=tag,people=np.concatenate(p),fold=np.concatenate(f),X=cat('X'),
             C=cat('ctrl'),membership=roster,Y=actual,y=y,k=k)

if __name__=='__main__':
    for g in sys.argv[1:]:
        if g in ('PC','VR'):extract_display(g)
        else:extract_lee(g)
        print('cached',g,flush=True)
