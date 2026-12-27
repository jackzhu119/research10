"""Verify the 39 original Kabbara recordings. Treat inferred keyboard labels separately."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import re
import numpy as np
import pandas as pd
from scipy.io import loadmat
from first_order import BASE,tab
from arabic_prompts import OUT as KEYS_DIR,table,KEYS,VARIANTS,prompts,recover
from prompt_sources import FOLDER
from erp_extract import eeg_view
from rotation_decomposition import save
from bin_control import fixed_map,project

DATA=BASE/'s496features'
CHANNELS='Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 Fz Cz Pz'.split()


def name(f):
    return tuple(map(int,re.match(r'Subject(\d+)[-_][sS]ession(\d+)',f.name).groups()))


def raw(f):
    q=loadmat(f,simplify_cells=True)['EEG']
    assert q['srate']==500 and q['trials']==1 and q['nbchan']==19 and q['xmin']==0
    names=[c['labels'].removeprefix('EEG ').removesuffix('-REF') for c in q['chanlocs']]
    if set(names)!=set(CHANNELS):raise ValueError(names)
    X=q['data'][[names.index(c)for c in CHANNELS]].T
    assert X.shape==(q['pnts'],19) and np.isfinite(X).all()
    records=q['event']
    if not len(records):
        return X,None,None,len(q['urevent'])
    fields=np.array([[v['latency']-1,v['type']]for v in records])
    if fields.shape!=(2310,2)or np.any(fields!=fields.astype(int)):raise ValueError('non-integral events')
    orig=np.array([[v['latency']-1,v['type']]for v in q['urevent']])
    np.testing.assert_array_equal(fields,orig)
    return X,fields[:,0].astype(int),fields[:,1].astype(int),len(orig)


def figure(session):
    return np.array([KEYS[VARIANTS.get(a,a)]for a in prompts()[session]])


def extract(job):
    f,donor,order=job
    who,s=name(f)
    X,t,c,preserved=raw(f)
    meta=dict(source=f.name,who=who,session=s,frames=len(X),original_events=preserved)
    key=KEYS_DIR/f'{who}-{s}.npz'
    if t is None:
        assert not key.exists()
        return dict(**meta,role='absent',recorded=0,kept=0,attended=0,commands=0,complete=0)
    with np.load(key)as q:
        np.testing.assert_array_equal(t,q['clock'].ravel())
        np.testing.assert_array_equal(c,q['codes'].ravel())
    assert donor!=who
    if c.max()==1:
        role='binary'
        y=c.astype(bool)
        coord=recover(order,c.reshape(14,165))
    else:
        role='display'
        np.testing.assert_equal(c,order.ravel())
        coord=figure(s)
        y=(order[:,:,None]==coord[:,None,:]).any(2).ravel()
    assert y.sum()==420 and np.array_equal(y,(order[:,:,None]==coord[:,None,:]).any(2).ravel())
    grid,edges,_,_=fixed_map(500)
    feature=eeg_view(X,dict(rate=500,tick=t))
    ok=feature['supported']
    support=(t>=100)&(t+300<=len(X))
    np.testing.assert_equal(ok,support)
    E=X[t[ok,None]+np.arange(grid[0],grid[-1])].astype(float)
    post,_=project(E,edges,True)
    pz=E[:,250:350,-1].mean(1)-E[:,:100,-1].mean(1)
    z=(t>=100)&(t+250<=len(X))
    # Pz uses identical support to the multivariate model.
    assert (z|~ok).all()
    assert post.shape==(ok.sum(),228)and np.isfinite(post).all()
    out=DATA/f'{who}-{s}.npz'
    save(out,tick=t,mask=ok,post=post,pz=pz,raw_bins=feature['x'][ok],labels=y,coords=coord,order=order)
    return dict(**meta,role=role,recorded=len(t),kept=ok.sum(),attended=y[ok].sum(),commands=14,
                complete=ok.reshape(14,165).all(1).sum())


def run():
    files=sorted((FOLDER/'30084').glob('*.set'))
    assert len(set(name(f)for f in files))==len(files)==39
    physical={k:z for k,(t,z) in table().items() if z.max()==11}
    jobs=[]
    for f in files:
        who,s=name(f)
        p=min(q for q in physical if q[0]!=who)
        jobs.append((f,p[0],physical[p]))
    with ProcessPoolExecutor(3)as pool:r=pd.DataFrame(pool.map(extract,jobs))
    r.to_csv(DATA/'catalog.csv',index=False)
    v=r.groupby('role').agg(people=('who','nunique'),runs=('source','size'),frames=('frames','sum'),
        original=('original_events','sum'),events=('recorded','sum'),kept=('kept','sum'),
        target_supported=('attended','sum'),commands=('commands','sum'),complete=('complete','sum')).reset_index()
    tab(496,'parity',v)
    print(v.to_string(index=False))


if __name__=='__main__':run()
