"""S570. Frozen rank-only and ordered-reference readouts, no physiological fit to labels of test commands."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from matrix_views import (OB, SCRIPT, load, name, seal)
from openbmi_native import NATIVE
from certified_order import fast_compatible
from waveform_overlap import partition,compatible
from varying_overlap import varying
from prompt_calibration import calibrate
from rotation_decomposition import save
from typing_packets import digest

OUT=BASE/'s570out'
MODES=['native','shared','independent','permuted']
MODELS=['script','character','donor_rank','own_rank','unrelated']
STEPS=60
JOBS=[(p,v)for p in range(1,55)for v in (1,2)]


def templates(personal,donor):
    # Positional role templates only. No physical incidence labels are inferred.
    a=personal.reshape(-1,STEPS).astype(int)
    b=donor.reshape(-1,STEPS).astype(int)
    nt,nq=len(a),len(b)
    assert nt==33 and nq==36
    def repeat(x):
        return np.broadcast_to(x,(nq,STEPS)).copy()
    q=np.array(list(SCRIPT['train']))
    keyed=[];size=[]
    for c in SCRIPT['test']:
        hit=a[q==c]
        if not len(hit):hit=a
        keyed.append(hit.sum(0));size.append(len(hit))
    return dict(script=(b,repeat(1)),character=(np.stack(keyed),repeat(np.array(size)[:,None])),
                donor_rank=(repeat(b.sum(0)),repeat(nq)),own_rank=(repeat(a.sum(0)),repeat(nt)),
                unrelated=(a[np.arange(nq)%nt],repeat(1)))


def readout(table,pos,eeg):
    """Certainties dominate. For fractional frequencies use Jeffreys log odds."""
    a,n=table
    assert a.shape==n.shape==pos.shape==eeg.shape and np.all((pos>=-1)&(pos<60))
    row=np.arange(len(a))[:,None]
    k=pos.clip(min=0)
    hit=a[row,k]
    miss=n[row,k]-hit
    logit=np.log((hit+.5)/(miss+.5))
    cap=1.+np.max(np.abs(logit))
    def offset(span):
        z=np.where(hit==0,-span,np.where(miss==0,span,logit))
        return np.where(pos<0,0.,z)
    # Design-only values are independent of the magnitudes of EEG votes.
    # Joint label certainties need only dominate the range within a command.
    return offset(cap),eeg+offset(cap+np.ptp(eeg,axis=1,keepdims=True))


def reconstruct(x,permutation,span):
    """Order is unknown on entry, including all command relationships."""
    z=np.ascontiguousarray(x[permutation])
    raw=fast_compatible(z)
    good=varying(z[:,:,None],raw)
    comp,rel=partition(len(z),good)
    # Only inferred groups of the requested size are used without membership.
    anon=np.full(len(z),-1,np.int32)
    for h,m in enumerate(np.bincount(comp)):
        if m!=span:continue
        r=np.flatnonzero(comp==h)
        if np.all(rel[r]>=0):anon[r]=np.argsort(np.argsort(rel[r]))
    ix=np.argsort(permutation)
    for e in [good,raw]:e[:,:2]=permutation[e[:,:2]]
    return dict(edges=good,raw=raw,component=comp[ix],time=rel[ix],anonymous=anon[ix])


def known_blocks(edges,n,span=STEPS):
    """Original command memberships are allowed here, never within-command order."""
    i,j,s=edges.T
    only=edges[i//span==j//span]
    c,t=partition(n,only)
    c=c.reshape(-1,span)
    t=t.reshape(c.shape)
    known=(np.ptp(c,axis=1)==0)&(t.min(1)>=0)
    pos=t.argsort(1).argsort(1)
    pos[~known]=-1
    return pos,t


def packet_views(p,v):
    key=name(OB,p,v,'test')
    with np.load(NATIVE/'wave'/key)as z:native=z['pz']
    x=native.astype(np.float32)
    rng=np.random.default_rng([570,p,v,1])
    noise=rng.standard_normal(x.shape).astype(np.float32)
    b=native.reshape(len(x),16,50)
    shuffled=rng.permuted(b,axis=2)
    np.testing.assert_array_equal(np.sort(b,axis=2),np.sort(shuffled,axis=2))
    # Known physical timing used ONLY to build a shared white control.
    with np.load(NATIVE/'mapping'/key)as z:t=z['t']
    trace=rng.standard_normal(int(t.max()+800))
    y=trace[t[:,None]+np.arange(800)]
    white=(y-y[:,:200].mean(axis=1,keepdims=True)).astype(np.float32)
    return x,white,noise,shuffled.reshape(x.shape).astype(np.float32)


def graphs(job):
    p,v=job
    key=name(OB,p,v,'test')
    arrays=packet_views(p,v)
    order=np.random.default_rng([570,p,v]).permutation(len(arrays[0]))
    result=dict(permutation=order)
    for label,x in zip(MODES,arrays):
        z=reconstruct(x,order,60)
        pos,rel=known_blocks(z['edges'],len(x))
        z.update(packet=pos,offset=rel)
        result.update({label+'_'+k:a for k,a in z.items()})
        if p==1 and v==1:
            # Independent first-difference versus four-sample index on each pilot input.
            assert set(map(tuple,fast_compatible(x[:60])))==set(map(tuple,compatible(x[:60])))
    save(OUT/'graphs'/key,**result)
    return p,v


def read(job):
    p,v=job
    fb=name(OB,p,v,'train')
    fq=name(OB,p,v,'test')
    trained=load('role',fb)['y']
    donor=load('role',name(OB,1,1,'test'))['y']
    template=templates(trained,donor)
    w,err=calibrate(load('wave',fb)['x'],trained)
    base=load('wave',fq)['x']@w
    # A row join makes the continuous EEG votes refer to the same physical
    # events as the unsorted MAT rows. It is not an input to reconstruction.
    with np.load(NATIVE/'mapping'/fq)as z:src=z['source']
    source=np.argsort(src)
    rank=source.reshape(-1,60)%60
    assert np.all(source//60==np.arange(len(source))//60)
    eeg=base[source].reshape(-1,60)
    details=dict(eeg=eeg,training_error=err,weight=w)
    with np.load(OUT/'graphs'/fq)as a:
        positions={'clock':rank,'anonymous':a['native_anonymous'].reshape(-1,60)}
        positions.update({k:a[k+'_packet']for k in MODES})
    for h,ix in positions.items():
        methods=['donor_rank','own_rank'] if h=='anonymous'else MODELS
        for k in methods:
            prior,joint=readout(template[k],ix,eeg)
            details[h+'_'+k+'_design']=prior
            details[h+'_'+k+'_joint']=joint
    save(OUT/'predictions'/fq,**details)
    return p,v


def inputs():
    seal(OB,True)
    s=pd.read_csv(ROOT/'results/S566/seal.csv').set_index('tag')
    for k in ['wave','mapping']:
        assert digest(list((NATIVE/k).glob('*.npz')))==s.loc[k].to_dict()


def signature():
    return [dict(kind=k,**digest([OUT/k/name(OB,p,v,'test')for p,v in JOBS]))for k in ['graphs','predictions']]


def run(pilot=False):
    if not pilot:inputs()
    jobs=JOBS[:1]if pilot else JOBS
    with ProcessPoolExecutor(2)as pool:
        for num,item in enumerate(pool.map(graphs,jobs),1):
            assert item==jobs[num-1]
            if num%12==0:print('graphs',num,flush=True)
        assert list(pool.map(read,jobs))==jobs
    if pilot:
        with np.load(OUT/'graphs'/name(OB,1,1,'test'))as z:
            print([(h,len(z[h+'_edges']),int((z[h+'_packet'][:,0]>=0).sum()))for h in MODES])
        return
    s=signature();tab(570,'seal',s);print(s,flush=True)


if __name__=='__main__':
    import sys
    run('pilot' in sys.argv)
