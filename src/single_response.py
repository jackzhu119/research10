"""S288b single-visit target-free training. No access to designated targets."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
from single_display import SITES,design,CORE,VIS
from response_pairs import Display,Pair,read,SCALP,METHODS
from response_moment import fit

def prior(nbins=7):
    w=np.zeros((nbins,len(SITES)))
    w[2:min(5,nbins),[SITES.index(j)for j in ['P3','PZ','P4']]]=1.
    return w.ravel()/w.sum()

def signal(x,view='post',nbins=7):
    a=x[:,:nbins,:16].astype(float)
    if view=='ocular':
        a=np.stack((x[:,:nbins,16]-x[:,:nbins,17],x[:,:nbins,18]),axis=-1).astype(float)
    else:a-=a.mean(-1,keepdims=True)
    return a.reshape(len(x),-1)

def data(base,k):
    folder=base/'s288features'
    files=sorted(folder.glob('wave-'+k+'-*/sub-*.npz'))
    assert len(files)==(40 if k==CORE else 286)
    for f in files:
        with np.load(f,allow_pickle=False)as a:
            assert list(a['sites'][:16])==SITES
            assert not {'targets','labels','conditions','codes'}.intersection(a.files)
            yield f.stem,dict(post=a['post'],pre=a['pre'],letters=a['letters'],rows=a['rows'])

def calibration(base,n):
    records=[];dictionary={}
    for sid,a in data(base,CORE):
        words,B,M,U=design(a['letters'])
        with np.load(base/'s288kernels'/(sid+'.npz'),allow_pickle=False)as w:
            np.testing.assert_array_equal(w['letters'],a['letters'])
            v={k:w[k]for k in METHODS if k!='shift'}
        rotation=np.roll(np.arange(len(B)).reshape(-1,40),20,axis=1).ravel()
        v['shift']=v['full'][np.ix_(rotation,rotation)]
        tag=f'D{len(dictionary)}'
        dictionary[tag]=Display(B,np.repeat(np.arange(5),40),M,v)
        x=M@signal(a['post'],nbins=n)
        records.append(Pair(tag,x,np.zeros_like(x)))
    return fit(records,dictionary,prior(n))

def spelling(base):
    _,obs,info=read(base,'spell17')
    m=[[x.upper()for x in SCALP].index(k)for k in SITES]
    def restrict(b):
        t=b.reshape(len(b),7,len(SCALP))[:,:,m]
        return (t-t.mean(2,keepdims=True)).reshape(len(b),-1)
    rec=[Pair(u.display,restrict(u.x),restrict(u.z))for u in obs]
    return fit(rec,info,prior())

def run(base):
    output=base/'s288fits';output.mkdir(exist_ok=True)
    for label,func in [('source',lambda:calibration(base,7)),('early',lambda:calibration(base,3)),
                       ('speller',lambda:spelling(base))]:
        C,shrink,q=func()
        np.savez_compressed(output/(label+'.npz'),covariance=C,shrink=shrink,
            **{k:v.vector for k,v in q.items()},
            **{k+'_summary':np.array([v.eigenvalue,v.second,v.polarity])for k,v in q.items()})
        print(label,[(k,round(float(v.eigenvalue),4),round(float(v.second),4))for k,v in q.items()],flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
