"""S472. Reload every state on CPU and re-score all registered held inputs.
No refitting, stochastic layers, threshold selection or label inputs.
"""
import numpy as np
from independent_net import (state_path, network, TAGS, SEEDS, ARMS, OUT,
                             SOURCE, EPOCHS)
from first_order import tab

def verify(tag):
    import torch
    with np.load(SOURCE/(tag+'.npz'),allow_pickle=False) as z:
        person,fold=z['person'],z['fold']
        x={arm:z[arm] for arm in ARMS}
    n,c,t=x[ARMS[0]].shape
    k=n//len(person)
    assert n==len(person)*k and all(v.shape==(n,c,t)for v in x.values())
    assert set(fold)==set(range(5))
    assert all(len(np.unique(fold[person==p]))==1 for p in set(person))
    out=[]
    for mode in ARMS:
        for test in ARMS if mode=='real' else [mode]:
            seen=np.zeros((len(SEEDS),len(person)),int)
            errors=[];count=0
            for si,seed in enumerate(SEEDS):
                for h in range(5):
                    dest=state_path(tag,seed,h,mode)
                    with np.load(dest,allow_pickle=False)as z:
                        ii=z['holdout']
                        np.testing.assert_array_equal(ii,np.flatnonzero(fold==h))
                        assert np.isfinite(z['loss']).all() and len(z['loss'])==EPOCHS
                        expected=z[test]
                    seen[si,ii]+=1
                    a=network(c,t)
                    with np.load(OUT/'models'/tag/dest.name,allow_pickle=False)as z:
                        params={key:torch.from_numpy(z[key])for key in z.files}
                    a.load_state_dict(params,strict=True)
                    a.eval()
                    q=torch.from_numpy(x[test].reshape(-1,k,c,t)[ii].reshape(-1,c,t))
                    with torch.inference_mode():
                        pred=torch.cat([a(batch)for batch in q.split(128)]).numpy()
                    val=np.diff(pred,axis=1).reshape(len(ii),k)
                    assert np.isfinite(val).all()
                    errors.append(np.max(np.abs(val-expected)))
                    np.testing.assert_allclose(val,expected,rtol=0,atol=1e-5)
                    count+=val.size
            np.testing.assert_array_equal(seen,np.ones_like(seen))
            out.append(dict(tag=tag,training=mode,evaluation=test,people=len(set(person)),
                       bags=len(person),fits=5*len(SEEDS),replayed_candidates=count,
                       max_absolute_error=max(errors),exact_folds=int(np.sum(np.array(errors)==0))))
    return out
if __name__=='__main__':
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data=[row for tag in TAGS for row in verify(tag)]
    tab(472,'replay',data)
    print('replayed',sum(x['replayed_candidates']for x in data),'logit differences, max deviation',
          max(x['max_absolute_error']for x in data))
