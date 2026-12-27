"""S460. Extract anonymous timing cues from paired experiments before scoring."""
import re,io,zipfile,sys,hashlib
import numpy as np
import pandas as pd
from scipy.io import loadmat
from first_order import BASE
from additional_marker_sources import HOME as RAW,record
from relative_times import decode,MIN_ROWS,OFFSETS
from censored_gaps import successor
from rotation_decomposition import save

HOME=BASE/'s460views'
MODES=['one','two','noise','disjoint']

def extract(g,b,key,a,ticks,ii):
    dest=HOME/g/b/(key+'.npz')
    if dest.is_file():
        with np.load(dest)as r:np.testing.assert_array_equal(r['ix'],ii)
        return
    if a.shape[0]<a.shape[1]:a=a.T
    X=a[:,1:17];X2=a[:,33:49]
    pair,run=map(int,key.split('-'))
    stage=14 if g=='bi2014b'else 15
    width=len(OFFSETS)
    out=[]
    for j in ii:
        u=ticks[j]
        positions=u[:,None]+OFFSETS
        starts=u-u[0]
        rng=np.random.default_rng([460,pair,run,stage,int(j)])
        noise=rng.normal(size=(starts.max()+width,16))
        inputs=[X[positions],X2[positions],noise[starts[:,None]+np.arange(width)],rng.normal(size=(12,width,16))]
        q=[]
        for m,x in enumerate(inputs):
            p=rng.permutation(len(u))
            _,G,_,_=decode(x,'sign',p,rng)
            q.append(successor(G))
        out.append(q)
    save(dest,ix=ii,lag=np.asarray(out).reshape(-1,len(MODES),12))

def rerun(g,j):
    from dual_views import HOME as FOLDER
    b='%02d'%j
    receipt=pd.read_csv(FOLDER/g/b/'recordings.csv')
    entries=record(g)
    for p in sorted((RAW/g/b).glob('*.zip')):
        with p.open('rb')as f:assert 'md5:'+hashlib.file_digest(f,'md5').hexdigest()==entries[p.name]['checksum']
        pair=int(re.search(r'group_(\d+)',p.name)[1])
        with zipfile.ZipFile(p)as z:
            for row in receipt[receipt.pair==pair].itertuples():
                dest=HOME/g/b/(row.source+'.npz')
                if dest.exists():continue
                a,=[v for k,v in loadmat(io.BytesIO(z.read(row.file))).items()
                    if not k.startswith('_')and v.ndim==2 and max(v.shape)>10000]
                with np.load(FOLDER/g/b/(row.source+'.npz'))as d:
                    extract(g,b,row.source,a,d['ticks'],d['ordinal'])
    q=len(list((HOME/g/b).glob('*.npz')))
    print(g,j,len(receipt),q,flush=True)
    assert q==len(receipt)

if __name__=='__main__':
    for j in sys.argv[2:]:rerun(sys.argv[1],int(j))
