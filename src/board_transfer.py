"""S603. Frozen four-sensor transport with an exact matched-schedule control."""
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from unlit_forecast import signature as weights_seal,OUT as TRAIN
from board_records import LOW,VIEW,signature as layout_seal,SITES
from board_predict import OUT as PERSONAL
from matrix_sources import COMMON
from prompt_calibration import DATA
from rotation_decomposition import save
from typing_packets import digest
from unlit_windows import centers,paired

OUT=BASE/'s603out'


def projection(v):
    m=np.asarray(v,float)
    return centers(m.reshape(-1,5,4)).reshape(m.shape)


def train():
    d=pd.read_csv(TRAIN/'fits.csv')
    assert COMMON==['Cz','P3','Pz','P4']
    assert weights_seal()==pd.read_csv(ROOT/'results/S601/seal.csv').iloc[0].to_dict()
    directions=[];n=0
    for _,g in d[(d.panel=='Lee')&(d.eligible==1)].groupby('person'):
        w=[]
        for q in g.itertuples():
            u=np.load(TRAIN/'packs'/(q.key+'.npz'))['weight']
            assert u.shape==(20,)and np.isfinite(u).all()and np.linalg.norm(u)>0
            w.append(u/np.linalg.norm(u));n+=1
        directions.append(np.mean(w,axis=0))
    assert n==103 and len(directions)==52
    raw=np.mean(directions,axis=0)
    x=projection(raw)
    assert np.linalg.norm(x)>0
    w=x/np.linalg.norm(x)
    save(OUT/'frozen.npz',w=w,sites=np.array(COMMON),fs=1000,bins=np.arange(6)*50)
    tab(603,'source',[dict(people=len(directions),fits=n,channels=4,windows=5,
             pooled_norm=np.linalg.norm(raw),projection_residual=np.linalg.norm(raw-x))])
    return w


def get(q):
    if q.panel=='noble':
        with np.load(DATA/f'test-{q.person:02d}.npz')as z:
            sites=list(z[f'{q.setting}_labels'])
    else:sites=SITES
    if not set(COMMON).issubset(sites):
        assert q.panel=='noble'and q.setting in [4,6]
        return
    with np.load(LOW/(q.key+'.npz'))as f:
        start=int(f['training'])
        v=f['raw'][start:]
        shape=v.shape[:2]
        z=v.reshape(*shape,5,len(sites))[:,:,:,[sites.index(c)for c in COMMON]]
        x=centers(z)
        assert x.shape==(*shape,20)
        return x,{k:f[k][start:]for k in ['side','far','tick','table','code']}


def check(p,first,other):
    x,a=first;y,b=other
    for col in a:np.testing.assert_array_equal(a[col],b[col])
    w=p['w']
    d=a['side'];f=a['far']
    j=paired(x-y,w,d,f)[1]
    np.testing.assert_allclose(j,p['delta'],rtol=1.e-11,atol=1.e-9)
    # Compare arbitrary shared slot offsets plus separate command constants.
    rng=np.random.default_rng(603)
    u=rng.normal(size=(*x.shape[:2],1))
    diff=[]
    for v in (x,y):
        h=(v@w)[...,None]+u+rng.normal(size=(len(v),1,1))
        diff.append(paired(h,np.ones(1),d,f)[1])
    err=abs(p['delta']-(diff[0]-diff[1])).max()
    assert err<1.e-9
    return err


def signature():
    return digest([OUT/'readouts.csv',*OUT.glob('*.npz')])


def run():
    w=train()
    assert layout_seal()==pd.read_csv(ROOT/'results/S602/inputs.csv').iloc[0].to_dict()
    t=pd.read_csv(PERSONAL/'log.csv')
    pairs={};log=[]
    for q in t.itertuples():
        u=get(q)
        if u is None:continue
        x,z=u
        a,b=z['side'],z['far']
        scores,delta,num=paired(x,w,a,b)
        with np.load(PERSONAL/(q.key+'.npz'))as ref:np.testing.assert_array_equal(num,ref['number'])
        save(OUT/(q.key+'.npz'),margin=delta,number=num,scores=scores,active=True)
        log.append(dict(panel=q.panel,key=q.key,person=q.person,setting=q.setting,run=q.run,
                  n=q.n,slots=z['tick'].size,queries=delta.size,possible=(num.min(2)>0).sum()))
        if q.panel in ['geo','matrix']:pairs[q.panel,q.person]=(u,delta)
    errors=[]
    for i in range(1,11):
        x,d=pairs['matrix',i];y,e=pairs['geo',i]
        errors.append(check(dict(w=w,delta=d-e),x,y))
    g=pd.DataFrame(log)
    g.to_csv(OUT/'readouts.csv',index=False)
    assert g.n.sum()==620 and len(g)==96
    tab(603,'alignment',[dict(people=10,commands=60,slots=5760,comparisons=60*630,
                                max_shift_error=max(errors))])
    tab(603,'seal',[signature()])
    print('four-site template, max common shift residual',max(errors))
    print(g.groupby('panel')[['n','queries','possible']].sum().to_string())


if __name__=='__main__':run()
