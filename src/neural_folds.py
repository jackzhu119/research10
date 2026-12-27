"""S475. Real-score predictions for inner folds. No auxiliary data in this module."""
import sys
from itertools import combinations
import numpy as np
from independent_net import (train,network,SOURCE,OUT as PRIMARY,SEEDS,EPOCHS,
                             TAGS,state_path)
from first_order import BASE,tab
from rotation_decomposition import save

OUT=BASE/'s475out'
PAIRS=list(combinations(range(5),2))

def data(tag):
    if tag not in TAGS:raise ValueError('unregistered task')
    with np.load(SOURCE/(tag+'.npz'),allow_pickle=False)as z:
        t={k:z[k]for k in ('real','label','fold','person','y')}
    fold=t['fold'];p=t['person']
    assert np.isfinite(t['real']).all()and set(fold)==set(range(5))
    assert len(set(zip(fold,p)))==len(set(p))
    return t

def path(tag,seed,j,k):
    if (j,k)not in PAIRS or seed not in SEEDS or tag not in TAGS:raise ValueError('unregistered combination')
    return OUT/tag/('%d_%d%d.npz'%(seed,j,k))

def setup():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

def nested(tag,seed):
    if seed not in SEEDS:raise ValueError('unregistered seed')
    V=data(tag)
    for j,k in PAIRS:
        train(tag,V,seed,j,'real',extra=k)
        assert path(tag,seed,j,k).exists()

def replay(tag,V,seed,j,k):
    import torch
    f=V['fold'];p=V['person'];lab=V['label']
    te=(f==j)|(f==k)
    assert not set(p[te])&set(p[~te])
    dest=path(tag,seed,j,k)
    with np.load(dest,allow_pickle=False)as z:
        np.testing.assert_array_equal(np.flatnonzero(te),z['holdout'])
        expected=z['real']
        curve=z['loss']
    assert len(curve)==EPOCHS and np.isfinite(curve).all()
    n,c,t=V['real'].shape
    x=V['real'].reshape(len(f),lab.shape[1],c,t)[te].reshape(-1,c,t)
    model=network(c,t)
    with np.load(OUT/'models'/tag/dest.name,allow_pickle=False)as z:
        model.load_state_dict({a:torch.from_numpy(z[a])for a in z.files},strict=True)
    model.eval()
    with torch.inference_mode():
        v=torch.cat([model(batch)for batch in torch.from_numpy(x).split(128)]).numpy()
    z=np.diff(v,axis=1).reshape(te.sum(),lab.shape[1])
    assert np.isfinite(z).all()
    np.testing.assert_allclose(z,expected,rtol=0,atol=1.e-5)
    meta=dict(tag=tag,seed=seed,first=j,second=k,train_people=len(set(p[~te])),held_people=len(set(p[te])),
         train_decisions=(~te).sum(),held_decisions=te.sum(),replayed_logits=z.size,
         first_loss=curve[0],last_loss=curve[-1],max_error=np.max(np.abs(z-expected)))
    return expected,meta

def place(E,f,values,j,k):
    sel=(f==j)|(f==k)
    if not sel.any()or values.shape!=(int(sel.sum()),E.shape[-1]):raise ValueError('held output misalignment')
    for outer,inner in [(j,k),(k,j)] if j!=k else [(j,k)]:
        if not np.isnan(E[outer,f==inner]).all():raise ValueError('duplicate evidence')
        E[outer,f==inner]=values[f[sel]==inner]

def assemble():
    rows=[]
    for tag in TAGS:
        V=data(tag)
        f=V['fold']
        allseeds=[]
        for seed in SEEDS:
            E=np.full((5,*V['label'].shape),np.nan)
            for j,k in PAIRS:
                q,r=replay(tag,V,seed,j,k)
                rows.append(r);place(E,f,q,j,k)
            for j in range(5):
                with np.load(state_path(tag,seed,j,'real'),allow_pickle=False)as z:
                    np.testing.assert_array_equal(z['holdout'],np.flatnonzero(f==j))
                    place(E,f,z['real'],j,j)
            assert np.isfinite(E).all()
            allseeds.append(E)
        save(OUT/(tag+'_nested.npz'),evidence=np.mean(allseeds,axis=0),
             person=V['person'],fold=f,y=V['y'])
    assert len(rows)==120
    tab(475,'replay',rows)
    print('inner models',len(rows),'logits',sum(r['replayed_logits']for r in rows),
          'max error',max(r['max_error']for r in rows))
if __name__=='__main__':
    setup()
    if sys.argv[1]=='assemble':assemble()
    elif sys.argv[1]=='train':
        for tag in ['BS','PC','VR','LCD']:nested(tag,int(sys.argv[2]))
    else:raise ValueError('train SEED or assemble')
