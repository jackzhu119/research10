"""S306. Review the actual provider design. No decoding or spectra here."""
from measure_source import BASE,SOURCE,ROOT,STANDARD,contents
from pathlib import Path
import numpy as np
import scipy.io as sio
import pandas as pd
from collections import Counter
import pickle,sys,hashlib,json

def path(g,j):return BASE/f'measure-{g}-{j:02}'
def receipt(g,j):
    check=ROOT.parent/'scratch/drive/jobs'/f'Measure-{g}-{j:02}.reassembled'
    if not check.exists():raise FileNotFoundError('Drive receipt')
    note=json.loads((path(g,j)/'source.json').read_text())
    p=path(g,j)/('test.npy'if g=='things'else 'observation.mat')
    with p.open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==note['observed_sha256']
    return p
class Loader(pickle.Unpickler):
    """Numpy object container from the provider, with explicit accepted types."""
    def find_class(self,module,name):
        if module in ('numpy.core.multiarray','numpy._core.multiarray')and name=='_reconstruct':
            try:from numpy._core.multiarray import _reconstruct
            except ImportError:from numpy.core.multiarray import _reconstruct
            return _reconstruct
        if module=='numpy'and name in ('ndarray','dtype'):return getattr(np,name)
        raise ValueError('Unexpected type in input')
    def persistent_load(self,pid):raise ValueError('Unexpected persistent ID')
def eeg(j):
    f=receipt('things',j)
    with f.open('rb')as stream:
        assert np.lib.format.read_magic(stream)==(1,0)
        shape,order,dt=np.lib.format.read_array_header_1_0(stream)
        assert shape==()and not order and dt.hasobject
        obj=Loader(stream).load()
        assert stream.read(1)==b''
    data=obj.item()
    assert set(data)=={'preprocessed_eeg_data','ch_names','times'}
    a=data['preprocessed_eeg_data'];t=np.asarray(data['times'])
    names=list(data['ch_names'])
    assert a.shape==(200,80,17,100)and t.shape==(100,)and len(names)==17 and np.all(np.diff(t)>0)
    assert np.isfinite(a).all()
    return a,t,names
def mouse(g,j):
    f=receipt(g,j)
    stim=sio.loadmat(f,variable_names=['stim'],squeeze_me=True,struct_as_record=False)['stim']
    labels=np.asarray(stim.istim).astype(int).reshape(-1)
    a=stim.resp
    assert a.ndim==2 and len(labels)==len(a) and np.isfinite(a).all()
    return labels,a
def describe(g,j):
    if g=='things':
        a,t,names=eeg(j)
        note=dict(group=g,number=j,conditions=len(a),minimum=a.shape[1],maximum=a.shape[1],features=len(names),
                  t0=t[0],t1=t[-1],dt=np.median(np.diff(t)),channels=' '.join(names))
        print(note,flush=True);return note
    labels,a=mouse(g,j)
    v,c=np.unique(labels,return_counts=True)
    print(g,j,len(labels),a.shape[1],len(v),list(zip(v[:4].tolist(),c[:4].tolist())),list(zip(v[-3:].tolist(),c[-3:].tolist())))
    for n in [2,3,4,6,8,12]:
        if len(labels)%n:continue
        l=labels.reshape(n,-1)
        rep=np.mean(l==l[0],axis=1)
        print(n,rep[:min(4,n)].round(3),np.array_equal(l,np.broadcast_to(l[0],l.shape)))
    print('head',labels[:30])
    print('lags',[(k,np.mean(labels[k:]==labels[:-k]).round(4))for k in [1,2,3,32,33,500,1000]if len(labels)>k])
    return dict(group=g,number=j)
if __name__=='__main__':describe(sys.argv[1],int(sys.argv[2]))
