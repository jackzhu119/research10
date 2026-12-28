"""S585. Independent implementation of the original Lee 32-sensor ERP receiver.

The five codebook rows of blocks are obtained separately, in openbmi_table.
BDF files were fully pinned and archived in S565. Only duplicated staging
material is released. The training and assessment features contain no labels.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,sys,time,hashlib
import pyedflib
import numpy as np
import pandas as pd
from scipy.signal import resample_poly,butter,lfilter
from scipy.io import loadmat
from first_order import BASE,ROOT,tab
from matrix_sources import LEE,source,ident,objects,checked
from matrix_views import OB,name,load
from openbmi_native import NATIVE,mkey
from openbmi_table import JOBS
from typing_packets import digest
from rotation_decomposition import save

CH='Fp1 Fp2 F7 F3 Fz F4 F8 FC5 FC1 FC2 FC6 T7 C3 Cz C4 T8 TP9 CP5 CP1 CP2 CP6 TP10 P7 P3 Pz P4 P8 PO9 O1 Oz O2 PO10'.split()
FEATURE=BASE/'s585views'
LOG=BASE/'s585checks'
STAGING=BASE/'s585dup'


def features(x,t):
    """Continuous data in microvolts, n_ch by n_samples. Native MAT ticks."""
    assert x.ndim==2 and x.shape[0]==32
    b,a=butter(5,[.5,40],fs=100,btype='bandpass')
    y=lfilter(b,a,resample_poly(x,1,10,axis=1,window=('kaiser',5.)),axis=1)
    # prep_resample divides real-valued t by 10; prep_segmentation rounds
    # with MATLAB positive half-up indexing and makes a 101-sample epoch.
    i=(np.asarray(t,dtype=np.int64)+5)//10-1
    assert i.min()>=20 and i.max()+80<y.shape[1]
    ix=i[:,None]+np.arange(-20,81)
    arr=y[:,ix]
    z=arr[:,:,20:100].reshape(32,len(i),10,8).mean(3)-arr[:,:,:21].mean(2,keepdims=True)
    assert np.isfinite(z).all()
    for j in [0,len(i)//2,len(i)-1]:
        orig=y[:,i[j]-20:i[j]+81]
        direct=np.stack([orig[:,k:k+8].mean(1)-orig[:,:21].mean(1)for k in range(20,100,8)],axis=-1)
        np.testing.assert_allclose(direct,z[:,j],atol=2.e-10)
    return z.transpose(1,0,2).reshape(len(i),-1).copy()


def read_bdf(path,key):
    with pyedflib.EdfReader(str(path))as d:
        assert d.getSignalLabels()[:32]==CH and (d.getSampleFrequencies()[:32]==1000).all()
        samples=d.getNSamples()[0]
        t=np.load(NATIVE/'mapping'/key)['t'].astype(int)
        z=np.empty((32,samples),float)
        step=[]
        for j in range(32):
            assert d.getPhysicalDimension(j)=='uV'
            z[j]=d.readSignal(j)
            step.append((d.getPhysicalMaximum(j)-d.getPhysicalMinimum(j))/
                        (d.getDigitalMaximum(j)-d.getDigitalMinimum(j)))
            if CH[j]=='Pz':
                np.testing.assert_array_equal(d.readSignal(j,digital=True),load('wave',key)['pz'])
    return z,t,np.array(step)


def duplicate(row):
    from external_sources import retrieve
    for attempt in range(5):
        try:
            a=retrieve((STAGING,row))
            assert 'sha256:'+a['sha256']==row['identity']
            return STAGING/LEE/row['file']
        except OSError:
            if attempt==4:raise
            time.sleep(10)


def release(row,f):
    if f.is_symlink() or not f.resolve().is_relative_to(STAGING):raise ValueError('temporary path')
    if 'sha256:'+checked(f,row)!=row['identity']:raise ValueError('pin')
    f.unlink()


def pilot():
    # Only the engineering subject for the second-reader and rounding check.
    row,=[v for v in objects(LEE)if v['file']==mkey(1,1)]
    path=duplicate(row)
    out=[]
    for r in source(LEE):
        p,v,c=ident(r)
        if p!=1 or v!=1:continue
        k=name(OB,p,v,c)
        f=duplicate(r)
        z,t,h=read_bdf(f,k)
        key='EEG_ERP_'+c
        a=loadmat(path,simplify_cells=True,variable_names=[key])[key]
        np.testing.assert_array_equal(a['chan'][:32],CH)
        np.testing.assert_array_equal(a['t'],t)
        x=np.ascontiguousarray(a['x'][:,:32].T,dtype=float)
        diff=max(float(np.max(np.abs(x[j,:len(y)]-y))/h[j])for j,y in enumerate(z))
        u=features(x,t);w=features(z,t)
        assert diff<=1. and np.isfinite(w).all()
        out.append(dict(phase=c,events=len(t),channels=32,verified=z.size,
                        tail=x.shape[1]-z.shape[1],max_steps=diff,abs_max=np.max(abs(u-w)),
                        rms=np.sqrt(np.mean((u-w)**2)),rms_source=np.sqrt(np.mean(u**2))))
        save(FEATURE/k,x=w)
        record(r,k,f,w)
        del x,z,a
    release(row,path)
    tab(585,'pilot',out)
    print(out,flush=True)


def record(row,key,f,w):
    LOG.mkdir(exist_ok=True)
    release(row,f)
    rec=dict(source=row['identity'][7:],bytes=row['bytes'],events=len(w),
        features=hashlib.sha256((FEATURE/key).read_bytes()).hexdigest())
    (LOG/(key+'.json')).write_text(json.dumps(rec,sort_keys=True)+'\n')


def one(r):
    k=name(OB,*ident(r));p=FEATURE/k
    h=LOG/(k+'.json')
    if h.exists():
        a=json.loads(h.read_text())
        assert r['identity'][7:]==a['source'] and hashlib.sha256(p.read_bytes()).hexdigest()==a['features']
        return 0
    f=duplicate(r)
    z,t,step=read_bdf(f,k)
    w=features(z,t)
    save(p,x=w)
    record(r,k,f,w)
    return len(t)


def batch(lo,hi,n=4):
    entries=[r for r in source(LEE)if lo<=ident(r)[0]<=hi]
    with ThreadPoolExecutor(n)as ex:
        for j,num in enumerate(ex.map(one,entries)):
            if j%8==7 or j==len(entries)-1:print('checked',j+1,'of',len(entries),flush=True)


def seal():
    entries=source(LEE)
    assert len(entries)==216 and all(one(r)==0 for r in entries)
    d=digest(list(FEATURE.glob('*.npz')))
    assert d['files']==216
    tab(585,'feature_seal',[d]);print(d)


if __name__=='__main__':
    if sys.argv[1]=='pilot':pilot()
    elif sys.argv[1]=='seal':seal()
    else:batch(*map(int,sys.argv[1:]))
