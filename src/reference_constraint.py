"""S265. Spatial referencing with known constraints and unknown identities.

Write X as m by T time-centered data, Z=P X, P=I-11'/m. A known
constraint w'X=0 with w'1 != 0 implies X=(I-1w'/(w'1)) Z. There is
no ambiguity. If w'1=0 the arbitrary common time series survives.
The same correction for an inexact constraint produces an error
-1(w'X)/(w'1), exactly. A bound on w'X defines a sharp ball of possible
common signals, not an estimate of sensor reliability.

If k>0 channels are zero and a=m-k are unconstrained, the active-column
Gram of P is I_a-11'/m. It has one eigenvalue k/m and the others 1.
So the referenced observation retains a common active signal attenuated
by sqrt(k/m) in Euclidean norm. Active-only CAR discards that signal.
FC1 is a known sentinel from the source audit, not assumed in general.

With only the number k of zeros known, every class of k equal rows of
Z yields a compatible inverse Z-1Z_i. For "at least k" use all classes
of size >=k. In particular one *unspecified* constant does not suffice.
Each candidate is realized, so the diameter is exactly sqrt(m) times
the largest Euclidean inter-row distance of eligible representatives.
The conditional center is a smallest enclosing ball in their trace
space. For any probability weights p, the variance under p lower-bounds
the squared radius (Pythagoras). At optimum the center is a convex
combination of farthest points, by the convex subgradient condition,
so the best of those bounds is exact. Compute a primal and dual bound
from the same weights. No assumption that actual Z has a known zero.
"""
from pathlib import Path
import sys,hashlib
from fractions import Fraction
import numpy as np,pandas as pd,pyedflib
from scipy.optimize import minimize
from reference_transfer import ROOT

def car(x):return x-x.mean(0)
def recover(z,w):
    w=np.asarray(w,dtype=float)
    if w.shape!=(len(z),)or w.sum()==0:raise ValueError('constraint does not determine the mean')
    return z-(w@z)/w.sum()

def ambiguity(gram,idx):
    """Return radius bracket and exact diameter for overall sensor/time RMS."""
    a=np.asarray(idx,dtype=int)
    if not len(a):raise ValueError('incompatible')
    if len(a)==1:return 0.,0.,0.
    G=gram[np.ix_(a,a)]
    sc=float(np.max(np.diag(G)))
    if sc==0:return 0.,0.,0.
    G=G/sc
    v=G.diagonal()
    dist=v[:,None]+v-2*G
    n=len(v)
    r=minimize(lambda p:p@G@p-p@v,np.full(n,1./n),jac=lambda p:2*(G@p)-v,
               method='SLSQP',bounds=[(0,1)]*n,constraints={'type':'eq','fun':lambda p:p.sum()-1.,
               'jac':lambda p:np.ones(n)},options=dict(ftol=1.e-14,maxiter=500))
    p=np.maximum(r.x,0.);p/=p.sum()
    lo=p@v-p@G@p
    hi=np.max(v-2*G@p+p@G@p)
    if hi-lo>1.e-6:raise ArithmeticError((lo,hi))
    return tuple(np.sqrt(sc*np.maximum([lo,hi,dist.max()],0.)))

def traces(f):
    with pyedflib.EdfReader(str(f))as r:
        assert np.all(r.getSampleFrequencies()[:32]==500)and all(r.getPhysicalDimension(i)=='uV' for i in range(32))
        names=r.getSignalLabels()[:32]
        raw=np.stack([r.readSignal(i,digital=True)for i in range(32)])
        x=np.stack([r.readSignal(i)for i in range(32)])
        units=[(Fraction(str(r.getPhysicalMaximum(i)))-Fraction(str(r.getPhysicalMinimum(i))))/
                   (r.getDigitalMaximum(i)-r.getDigitalMinimum(i))for i in range(32)]
        ann=r.readAnnotations()
    return x,raw,names,units,ann

def classes(raw,units):
    """Exact AC equality under decimal EDF calibration. Compare integer shapes and scales."""
    tags={};a=[]
    for j,(v,k) in enumerate(zip(raw,units,strict=True)):
        v=v.astype('int64')-int(v[0])
        d=int(np.gcd.reduce(v))
        if d==0:tag=None
        else:
            v//=d
            tag=(k*d,hashlib.sha256(v.tobytes()).digest())
            if tag in tags:np.testing.assert_array_equal(v,tags[tag][1])
        if tag not in tags:tags[tag]=[[],v]
        tags[tag][0].append(j)
    return [v[0] for v in tags.values()]

def local(x,raw,units,names):
    m,T=raw.shape
    flat=np.ptp(raw,axis=1)==0
    k=int(sum(flat));a=m-k
    assert k and a>1 and flat[names.index('FC1')]
    groups=classes(raw,units)
    active=x[~flat]
    xc=x-x[:,:1]
    X=xc-xc.mean(1,keepdims=True)
    Z=car(X)
    w=np.zeros(m);w[names.index('FC1')]=1
    err=np.abs(X-recover(Z,w)).max()
    np.testing.assert_allclose(Z[flat],np.tile(-X.mean(0),(k,1)),atol=1.e-11)
    A=X[~flat];avg=A.mean(0)
    gram=Z@Z.T/T
    full=np.trace(gram);extra=a*k/m*np.mean(avg**2)
    B=car(A)
    within=np.sum(B*B)/T
    np.testing.assert_allclose(full-within,extra,atol=1.e-8,rtol=1.e-11)
    noflat=(A@A.T)/T;caractive=(B@B.T)/T
    rank=np.linalg.matrix_rank
    classes_k=[u[0]for u in groups if len(u)==k]
    lo,hi,diam=ambiguity(gram,[u[0]for u in groups])
    return dict(electrodes=m,active=a,flat=k,AC_groups=len(groups),copies=m-len(groups),
       exact_k_candidates=len(classes_k),at_least_one_candidates=len(groups),
       diameter=diam,radius_lo=lo,radius_hi=hi,unit='uV',
       rank0=rank(noflat,hermitian=True),rank_car=rank(gram,hermitian=True),
       rank_active_car=rank(caractive,hermitian=True),max_recovery_error=err,
       smallest_gain=np.sqrt(k/m),common_fraction=extra/full,
       flat_fraction=np.diag(gram)[flat].sum()/full,FC1_rms=np.sqrt(w@gram@w),
       active_mean_rms=np.sqrt(avg@avg/T))

def support(x,raw,names,samples,labels):
    file_flat=np.ptp(raw,axis=1)==0
    for start,L,kind,task in samples:
        if start+L>x.shape[1] or start<0:raise ValueError('support')
        block=x[:,start:start+L]
        flat=np.ptp(raw[:,start:start+L],axis=1)==0
        v=block-block[:,:1];ref=car(v);active=car(v[~flat])
        np.testing.assert_allclose(ref-ref[names.index('FC1')],v,atol=2.e-10)
        c=names.index('C3')
        yield dict(kind=kind,start=start,task=task,channel_windows=len(flat),constant=flat.sum(),
               whole_record=file_flat.sum(),new_constant=np.sum(flat&~file_flat),
               constant_changed=np.sum(np.ptp(ref[flat],axis=1)>0),
               FC1_changed=int(np.ptp(ref[names.index('FC1')])>0),C3_constant=int(flat[c]),
               C3_car_changed=int(flat[c]and np.ptp(ref[c])>0),
               excluded=int(flat.sum()),retained_active=len(active),active_unchanged=int((np.ptp(active,axis=1)==0).sum()))

def study(base):
    d=base/'s265';d.mkdir(exist_ok=True)
    m=base/'ms'
    k=pd.read_csv(ROOT/'catalog/source_Moving_motion.csv')
    v=pd.read_csv(ROOT/'catalog/Moving_derivative.csv')
    checks=[];files=[];windows=[];events=[]
    def read(r):
        f=m/r.dataset/r.file
        assert 'sha256:'+hashlib.sha256(f.read_bytes()).hexdigest()==r.identity
        return traces(f)
    for pid in range(1,12):
        src=k[k.file.str.contains(f'Subj_{pid:02}_')].iloc[0]
        der=v[v.file.str.startswith(f'sub-{pid}/')].iloc[0]
        a=read(src);b=read(der)
        x,raw,names,units,(at,dt,c)=a
        y,dig,labels,gain,(bt,db,t)=b
        assert names==labels and raw.shape==dig.shape==(32,291000)
        np.testing.assert_array_equal(np.ptp(raw,axis=1)==0,np.ptp(dig,axis=1)==0)
        scale=np.array([float(r)for r in gain])[:,None]
        error=np.abs(y-x)/scale
        bids=pd.read_csv(next((m/'Moving-Meta'/f'sub-{pid}').rglob('*events.tsv')),sep='\t')
        offsets=np.rint(at*500).astype(int)
        codes=np.array([int(s.removeprefix('Trigger#'))for s in c])
        np.testing.assert_array_equal(codes,np.arange(len(c))%17+1)
        assert np.allclose(offsets,at*500,atol=1.e-8,rtol=0.)
        keys={1:'rest',3:'open_close',7:'rest',9:'wrist_rotation',13:'rest',15:'finger_tapping'}
        ix=np.flatnonzero(np.isin(codes,list(keys)))
        y0=np.array([keys[j]for j in codes[ix]])
        np.testing.assert_array_equal(offsets[ix],bids['sample'].values)
        np.testing.assert_array_equal(y0,bids.trial_type.values)
        np.testing.assert_array_equal(offsets[ix],np.rint(bt*500).astype(int))
        np.testing.assert_array_equal(y0,t)
        np.testing.assert_allclose(db,6.)
        np.testing.assert_allclose(bids.duration,6.)
        np.testing.assert_allclose(bids.onset*500,offsets[ix],atol=1.e-8,rtol=0.)
        samples=[(1250*j,1250,'grid','all')for j in range(raw.shape[1]//1250)]
        for l,j in enumerate(ix):
            complete=offsets[j]+3000<=raw.shape[1]
            events.append(dict(person=pid,start=offsets[j],code=codes[j],task=y0[l],complete=complete))
            if complete:samples.append((offsets[j],3000,'bids',y0[l]))
        files.append(dict(person=pid,samples=raw.size,flat=(np.ptp(raw,axis=1)==0).sum(),
          triggers=len(c),events=len(ix),complete=sum(h[2]=='bids'for h in samples),
          errors_above_half_step=np.sum(error>.5),max_error_steps=error.max(),
          max_error_uv=np.abs(x-y).max(),C3_index=names.index('C3')))
        del error
        for role,(u,r,n,s,_)in [('source',a),('derivative',b)]:
            checks.append(dict(person=pid,release=role,**local(u,r,s,n)))
            windows+=list(dict(person=pid,release=role,**z)for z in support(u,r,n,samples,labels))
    a=pd.DataFrame(files);b=pd.DataFrame(checks);w=pd.DataFrame(windows)
    a.to_csv(d/'records.csv',index=False);b.to_csv(d/'checks.csv',index=False)
    w.to_csv(d/'windows.csv',index=False);pd.DataFrame(events).to_csv(d/'events.csv',index=False)
    out=ROOT/'results/S265';out.mkdir(exist_ok=True)
    z=a[['samples','flat','triggers','events','complete','errors_above_half_step']].sum().to_dict()
    z.update(max_error_steps=a.max_error_steps.max(),max_error_uv=a.max_error_uv.max(),people=len(a))
    pd.DataFrame([z]).to_csv(out/'transfer.csv',index=False)
    fields=[k for k in b.select_dtypes('number') if k!='person']
    q=b.groupby('release')[fields].agg(['mean','min','max','median']).stack(0,future_stack=True)
    q.index.names=['release','measurement'];q.to_csv(out/'inversion.csv')
    v=w.drop(columns=['start','person']).groupby(['release','kind','task'])
    h=v.sum();h['segments']=v.size();h.to_csv(out/'windows.csv')
    print(z);print(q.loc['source'].round(9).to_string())
    print(h.to_string())
if __name__=='__main__':study(Path(sys.argv[1]))
