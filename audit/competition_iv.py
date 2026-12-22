"""Independent path and label reconciliation against original organizers."""
from pathlib import Path
import io,zipfile,hashlib,sys
import numpy as np
import pandas as pd
from scipy.io import loadmat
from nemar_screen import fetch
from multisite_source import sha
from order_generalize import read
SOURCE='https://www.bbci.de/competition/iv/results/'
PINS={'A':('labels.zip','ds2a','a5e21dbd7e92d2959a3579d18de0defa9ca1a85eec17931118f81dbe141c6302'),
      'B':('labels2b.zip','ds2b','e0b7a96b0bef76cd83bba9d5a0662a3caaa8979b69b5707b72cc723bf958cd8a')}

def released(base):
    res=fetch(SOURCE,base/'res.html')
    for k,(name,site,digest) in PINS.items():
        url=site+'/true_labels.zip'
        if url.encode() not in res:raise ValueError('Not linked')
        data=fetch(SOURCE+url,base/name)
        if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('Release changed')
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            assert z.testzip() is None
            names=set()
            for p in range(1,10):
                for d in range(1,3 if k=='A' else 6):
                    mark='T' if d<=(1 if k=='A' else 3) else 'E'
                    member=f'A{p:02}{mark}.mat' if k=='A' else f'B{p:02}{d:02}{mark}.mat'
                    y=loadmat(io.BytesIO(z.read(member)))['classlabel']
                    assert y.shape[1]==1 and np.all(y==y.astype(int))
                    y=y.ravel().astype(int)-1
                    assert set(y)==set(range(4 if k=='A' else 2))
                    names.add(member)
                    yield k,p,d,mark,y
            assert names==set(z.namelist()) and len(names)==len(z.namelist())

def run(root,base,dest):
    a=read(root/'new/GrazInputs')
    b=root/'inputs/Common135'
    cert=pd.read_csv(b/'receipts.csv').set_index('file')
    rows=[]
    for k,p,d,role,y in released(base):
        if k=='A':
            local=np.concatenate([a['Graz',p,d,r]['y'] for r in range(1,7)])
        else:
            f=b/f'Graz2b-{p:03}.npz'
            assert sha(f)==cert.loc[f.name,'sha256']
            with np.load(f) as z:local=z['y'][z['visit']==d]
        rows.append(dict(study=k,person=p,day=d,split=role,n=len(y),diff_length=len(y)-len(local),
            mismatches=sum(y[:len(local)]!=local[:len(y)]),path=tuple(y)))
    t=pd.DataFrame(rows);out=[]
    for (k,s),v in t.groupby(['study','split']):
        tr=t[(t.study==k)&(t.split=='T')]
        out.append(dict(study=k,split=s,paths=len(v),unique=v.path.nunique(),events=v.n.sum(),
            abs_length=v.diff_length.abs().sum(),mismatches=v.mismatches.sum(),
            matches=sum(r.path in tr.path.tolist() for r in v.itertuples()),
            other_matches=sum(r.path in tr.path[tr.person!=r.person].tolist() for r in v.itertuples())))
    dest.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(out).to_csv(dest/'agreement.csv',index=False)
    print(pd.DataFrame(out).to_string(index=False))
    assert all(q['abs_length']==q['mismatches']==0 for q in out)
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
