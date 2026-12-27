"""S476/477. Real waveform replay and paired no-response challenge.

Run whole_input.py <LCD|BS|PC|VR> real then whole_input.py <tag> noise.
Store only the compact private prediction and verification arrays.
"""
import gc
import json
import sys
import time
import numpy as np

from first_order import BASE
from frozen_input import (coefficients, neural, hidden_head, explicit_head,
                          roster, top, STACK)
from waveform_inputs import plans, batches
from independent_net import DEVS, TAGS, SOURCE
from neural_folds import setup
from rotation_decomposition import save

REPEATS=16


def folder(real):
    return BASE/('s477out' if real else 's476out')


def dest(tag,draw):
    return folder(draw is None)/(tag+('' if draw is None else f'_{draw:02d}')+'.npz')


def measure(tag,x,fold,pars,ex):
    """Only the explicit arm receives ex. Test truth is not a parameter."""
    net=neural(tag,x.tensor,fold)
    pred=hidden_head(net,x.nodes,x.code,fold,pars)
    wh=hidden_head(net,x.whole,x.code,fold,pars) if x.whole is not x.nodes else pred
    return dict(neural=net, hidden=pred, whole=wh, explicit=explicit_head(net,fold,ex),
                edges=x.edges,whole_edges=x.whole_edges,clock_errors=x.clock_errors,
                nodes=x.nodes,whole_nodes=x.whole,code=x.code)


def routecheck(code,membership):
    m=roster(code,membership.shape[-1])
    # Compare unordered roster multiplicities independent of row position.
    def clean(a):
        j=np.packbits(a,axis=2)
        u=np.zeros(j.shape[:2],np.uint64)
        for bit in j.transpose(2,0,1):
            u=(u<<8)+bit.astype(np.uint64)
        return np.sort(u,axis=1)
    np.testing.assert_array_equal(clean(m),clean(membership))


def real_checks(tag,P,acc,cert):
    with np.load(SOURCE/(tag+'.npz'),allow_pickle=False) as z:
        expected=z['real'].reshape(acc['real'].tensor.shape)
    with np.load(STACK/(tag+'_stack.npz'),allow_pickle=False) as z:
        base={k:z[k]for k in ('eeg','joint_explicit','joint_hidden')}
    for m in ['real','reflected','restored']:
        tensor=acc[m].tensor
        cert[m+'_tensor_max']=float(np.max(abs(tensor-expected)))
        cert[m+'_tensor_mismatches']=int(np.count_nonzero(tensor!=expected))
        cert[m+'_tensor_size']=int(tensor.size)
        for name,col in [('neural','eeg'),('explicit','joint_explicit'),('hidden','joint_hidden')]:
            x,y=P[m][name],base[col]
            err=np.max(abs(x-y))
            cert[m+'_'+name+'_max']=float(err)
            cert[m+'_'+name+'_changes']=int(np.count_nonzero((top(x)!=top(y)).any(1)))
            if m=='real':
                np.testing.assert_allclose(x,y,rtol=1.e-6,atol=1.e-5)
                np.testing.assert_array_equal(top(x),top(y))
    cert['source_decisions']=len(base['eeg'])


def evaluate(tag,schedule,locked,draw):
    # The explicit design control has fixed contributions. The hidden branch
    # sees only output arrays from the shared tensor plus operational routing.
    a,pars,ex,checks=locked
    acc,cert=batches(tag,schedule,draw)
    P={}
    for name,x in acc.items():
        routecheck(x.code,a.membership)
        P[name]=measure(tag,x,a.fold,pars,ex)
        if name=='disjoint':
            np.testing.assert_allclose(P[name]['nodes'][:,:,0],1)
            np.testing.assert_array_equal(P[name]['nodes'][:,:,1],0)
            np.testing.assert_array_equal(top(P[name]['hidden']),top(P[name]['neural']))
    if draw is None:
        real_checks(tag,P,acc,cert)
        cert.update(views=checks)
    meta=dict(person=a.people,fold=a.fold,y=a.y,
              evidence=np.asarray(json.dumps(cert)),draw=-1 if draw is None else draw,
              stimuli=np.array(len(a.y)*a.C.shape[2]))
    save(dest(tag,draw),**meta,**{m+'_'+k:v for m,p in P.items() for k,v in p.items()})


def run(tag,job,draws):
    if tag not in TAGS or job not in ('real','noise'):
        raise ValueError('task')
    real=job=='real'
    if not real and not dest(tag,None).is_file():raise ValueError('verify the original held scores first')
    if (real and draws) or any(i not in range(REPEATS) for i in draws):
        raise ValueError('unexpected draw')
    setup()
    start=time.monotonic()
    locked=coefficients(tag)
    schedule=plans(tag)
    assert len(schedule)==len(locked[0].y)
    print(tag,job,'frozen readouts loaded',round(time.monotonic()-start,2),flush=True)
    jobs=[None] if real else draws or list(range(REPEATS))
    for i in jobs:
        if dest(tag,i).exists():
            with np.load(dest(tag,i),allow_pickle=False) as z:
                np.testing.assert_equal(z['fold'],locked[0].fold)
                assert int(z['draw'])==(-1 if i is None else i)
            continue
        t=time.monotonic()
        evaluate(tag,schedule,locked,i)
        gc.collect()
        print(tag,job,i,'seconds',round(time.monotonic()-t,2),flush=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    run(sys.argv[1],sys.argv[2],[int(i)for i in sys.argv[3:]])
