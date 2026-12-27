"""S441. Pre/post rest donor windows. Inputs are unannotated recordings only."""
from pathlib import Path
import re,sys,io,hashlib,zipfile
import numpy as np
import pandas as pd
from scipy.io import loadmat
from first_order import BASE,tab
from marker_views import SOURCE
from schedule_source import items
from rotation_decomposition import save

DEST=BASE/'s441rest'
CONDITIONS=['fixing_before','eyesclosed_before','fixing_after','eyesclosed_after']
SENSORS=('AFz','FC1','FC2','Cz','CP1','CP2','Pz','Oz')
FS=512


def decode(v):
    if v.ndim!=2:raise ValueError(v.shape)
    if v.shape[0]<v.shape[1]:v=v.T
    assert v.shape[1]==33,v.shape
    return v


def extract(j):
    g='bi2015'
    folder=SOURCE/g
    header=(folder/'metadata/Header.csv').read_text().strip().split(',')
    cols=[header.index(s)for s in SENSORS]
    assert cols==[3,9,10,14,18,19,23,28]
    fields=items(g)
    files=[n for n in sorted(fields)if n.endswith('_mat.zip')]
    files=files[(j-1)*4:j*4]
    assert files
    output=DEST/('%02d'%j)
    output.mkdir(exist_ok=True,parents=True)
    rows=[]
    for f in files:
        subject=int(re.search(r'subject_0?(\d+)',f)[1])
        path=folder/('%02d'%j)/f
        assert path.is_file()
        # Hold a read handle so retirement of the already verified ZIP after
        # its private upload cannot silently change the input during extraction.
        with open(path,'rb') as fp:
            checksum='md5:'+hashlib.file_digest(fp,'md5').hexdigest()
            assert checksum==fields[f]['checksum']
            fp.seek(0)
            with zipfile.ZipFile(fp) as p:
                names=[n for n in p.namelist()if n.lower().endswith('.mat')and '__MAC'not in n]
                recordings={}
                for condition in CONDITIONS:
                    q=dict(person=subject,condition=condition,any_file=0,enough=0,usable=0)
                    rows.append(q)
                    matches=[n for n in names if n.lower().endswith('_'+condition+'.mat')]
                    if not matches:continue
                    assert len(matches)==1
                    q.update(any_file=1)
                    raw=loadmat(io.BytesIO(p.read(matches[0])))
                    arrays=[a for k,a in raw.items()if not k.startswith('_')and isinstance(a,np.ndarray)
                              and a.ndim==2 and max(a.shape)>1000]
                    assert len(arrays)==1
                    data=decode(arrays[0])
                    q.update(duration=len(data)/FS,columns=data.shape[1]-1)
                    W=60*FS
                    if len(data)<W:continue
                    start=(len(data)-W)//2
                    z=data[start:start+W]
                    t=z[:,0].astype(float)
                    x=np.ascontiguousarray(z[:,cols],dtype=np.float32)
                    q.update(enough=1,max_time_error_seconds=np.max(abs(t-t[0]-np.arange(len(t))/FS)),
                            nonmonotone=(np.diff(t)<=0).sum(),flat_channels=(np.ptp(x,axis=0)==0).sum(),
                            nonfinite=int((~np.isfinite(x)).sum()))
                    if q['nonfinite']or q['nonmonotone']:continue
                    q.update(usable=1,start=start,sha256=hashlib.sha256(x.tobytes()).hexdigest())
                    recordings[condition]=x
                if recordings:save(output/('%02d.npz'%subject),**recordings)
    d=pd.DataFrame(rows)
    d.to_csv(output/'checks.csv',index=False)
    print('donor batch',j,d.groupby('condition').usable.sum().to_dict(),flush=True)


def describe():
    v=pd.concat([pd.read_csv(f)for f in sorted(DEST.glob('??/checks.csv'))])
    assert v.person.nunique()==43 and not v.duplicated(['person','condition']).any()
    stats=[]
    for g,x in v.groupby('condition'):
        y=x[x.usable==1]
        stats.append(dict(condition=g,subjects=len(x),files=x.any_file.sum(),long_enough=x.enough.sum(),
               eligible=len(y),unique=y.sha256.nunique(),minimum=y.duration.min(),maximum=y.duration.max(),
               time_error=y.max_time_error_seconds.max(),flat_total=y.flat_channels.sum()))
    tab(441,'coverage',stats)
    print(pd.DataFrame(stats).to_string(index=False))


if __name__=='__main__':
    for s in sys.argv[1:]:
        if s=='summary':describe()
        else:extract(int(s))
