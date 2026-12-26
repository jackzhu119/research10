"""S418 and S420. Re-derive profiles only after comparing the S391 tables and S412 matrices."""
import sys,re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from erp_extract import BASE,SOURCE,chunks,sha,parse_ep,parse_speier
from timing_transfer import score
from rotation_decomposition import extract,save,HOME
from scipy.sparse import coo_matrix


def incidence(t,u,step,k):
    """Interpolation followed by 4-point pooling, centered later. Rows: K x 100."""
    r=len(t)//k
    assert np.all(np.bincount(u)==r)
    grid=t[:,None]+np.arange(400)*step
    start=np.floor(grid).astype(int)
    f=grid-start
    ix=u[:,None]*100+np.arange(400)//4
    values=np.stack([1-f,f])/(4*np.sqrt(r))
    rows=np.tile(ix.ravel(),2)
    cols=np.r_[start.ravel(),start.ravel()+1]
    A=coo_matrix((values.ravel(),(rows,cols)),shape=(k*100,int(start.max()+2))).tocsr()
    A.eliminate_zeros()
    assert np.allclose(A.sum(1),np.sqrt(r))
    return A


def run(g,j):
    tag='%s-%02d'%(g,j)
    def one(pair):
        i,item=pair
        key=tag+'-%03d'%i
        dest=HOME/(key+'.npz')
        archive=BASE/'s420input'/(key+'.npz')
        if dest.is_file()and archive.is_file():return
        s=item['path']
        person=int(re.search(r'subject(\d+)/',s)[1]if g=='EP'else re.search(r'Subject_(\d+)_',s)[1])
        b=(SOURCE/tag/s).read_bytes()
        assert sha(b)==item['sha256']
        _,obs,labels=(parse_ep if g=='EP'else parse_speier)(b)
        with np.load(BASE/'s412features'/(key+'.npz'))as a:prev=dict(a)
        profiles=[];pooled=[]
        def record(trial,t,u,step,S,shift,white,R):
            k=len(S)
            entry=np.stack([extract(v,70)for v in (S,shift,white)])
            pos=slice(3*len(profiles),3*len(profiles)+3)
            assert np.all(prev['trial'][pos]==trial)and list(prev['view'][pos])==['real','shift','noise']
            np.testing.assert_allclose(prev['X'][pos],entry.sum(axis=1),rtol=1e-9,atol=1e-9)
            profiles.append(entry)
            z=np.stack([S,white]).reshape(2,k,100,4,32).mean(3)/np.sqrt(len(u)/k)
            A=incidence(t,u,step,k)
            np.testing.assert_allclose((A@R[:A.shape[1]]).reshape(k,100,32),z[1],atol=1.e-10,rtol=1.e-10)
            pooled.append(dict(t=t,u=u,step=step,x=z,n=len(u),trial=trial))
        rows=pd.DataFrame(score(g,b,obs,labels,person,tag,i,replay=record))
        ref=pd.read_csv(BASE/'s391out'/(key+'.csv'))
        pd.testing.assert_frame_equal(ref,rows,check_dtype=False,check_like=True,rtol=1e-10,atol=1e-10)
        if profiles:
            assert len(profiles)*3==len(prev['X'])
            for name in ['t','u']:
                maxlen=max(z['n']for z in pooled)
                for z in pooled:z[name]=np.pad(z[name],(0,maxlen-z['n']),constant_values=-1)
            save(archive,**{name:np.stack([u[name]for u in pooled])for name in pooled[0]})
            save(dest,X=np.stack(profiles),view=['real','shift','noise'])
        else:
            assert not prev
            save(archive)
            save(dest)
    with ThreadPoolExecutor(2)as p:list(p.map(one,enumerate(chunks(g,j))))
    print(tag,'verified',len(chunks(g,j)),flush=True)


if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
