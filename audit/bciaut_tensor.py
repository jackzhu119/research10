"""S558. Transform a verified MAT archive read-only to S472 network features."""
import sys,zipfile,hashlib
from io import BytesIO
import numpy as np
import pandas as pd
from scipy.io import loadmat
from first_order import BASE
from bciaut_parse import ZIP,KEYS,VIEWS,name,OUT as PREVIOUS
from bciaut_source import manifest
from independent_net import down
from rotation_decomposition import save

WAVES=BASE/'s558views'
OUT=BASE/'s558out'


def transform(x):
    # Row-wise baseline and common-average reference. The physical zero at
    # sample 50 is the convention of the redistributed event annotations.
    x=np.ascontiguousarray(x[:,:,:200],dtype=np.float64)
    x-=x[:,:,:50].mean(axis=2,keepdims=True)
    x-=x.mean(axis=1,keepdims=True)
    return down(x,250)


def prepare(p):
    row=manifest()[p-1]
    file=ZIP/row['file']
    meta=pd.read_csv(PREVIOUS/f'zip-{p:02d}.csv').iloc[0]
    with file.open('rb')as stream:
        assert file.stat().st_size==row['bytes']==meta['bytes']
        assert hashlib.file_digest(stream,'sha256').hexdigest()==meta.sha256
        stream.seek(0)
        with zipfile.ZipFile(stream)as z:
            for v in range(1,8):
                f=name(p,v)
                a={}
                for phase in ('train','test'):
                    k=phase+'Data'
                    r=f'SBJ{p:02d}/S{v:02d}/{phase.capitalize()}/{k}.mat'
                    x=loadmat(BytesIO(z.read(r)))[k].transpose(2,0,1)
                    with np.load(VIEWS/f)as src:
                        np.testing.assert_array_equal(x[:,5],src[phase+'_pz'])
                    with np.load(KEYS/f)as src:
                        assert x.shape==(len(src[phase+'_y']),8,350)
                    a[phase]=transform(x)
                scale=np.sqrt(np.mean(a['train'].astype(float)**2))
                assert 0<scale<np.inf
                data=np.concatenate((a['train'],a['test']))/np.float32(scale)
                save(WAVES/f,x=data,scale=scale)
    print('verified and transformed',p,flush=True)


if __name__=='__main__':
    for j in map(int,sys.argv[1:]):prepare(j)
