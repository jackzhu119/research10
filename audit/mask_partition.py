"""S663: make the full per-key diagnostic table before reading target keys."""
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from phase_transfer import CONFIG,SRC,LOCK,BASE,ROOT,check,save,digest,tab
from role_groups import repetition,witness,components
PART=BASE/'s663parts'
FIELDS='forced entire unique support pairs twice'.split()


def design(g):
    n,k,R,_=CONFIG[g]
    p=SRC/(g+'.npz')
    check(p,648,'panel',g)
    check(LOCK/(g+'.npz'),660,'panel',g)
    with np.load(p)as z:a=z['design'].astype(int)
    assert a.shape[1:]==(n*R,36)
    assert (a.reshape(-1,n,36).sum(1)==k).all()
    labels=np.repeat(np.arange(R),n)
    rec=[];cert=[];worst=[]
    for x in a:
        z,ok=components(x)
        vary=(x!=x[:,:1]).any(1)
        v=witness(x,labels)
        cert.append([vary.sum(),int(v is not None),len(np.unique(z[vary])),int(ok)])
        s=repetition(x,n)
        rec.append([[r[j]for j in FIELDS]for r in s])
        worst.append([r['universal']for r in s])
    cert=np.asarray(cert)
    out=PART/(g+'.npz')
    save(out,fields=FIELDS,mode=[r['mode']for r in s],records=np.array(rec,dtype='i4'),cert=cert,worst=worst)
    row=dict(panel=g,prompts=len(a),rows=len(a)*n*R,varying=cert[:,0].sum(),depends_some_prior=cert[:,1].sum(),
       uniform_certified=cert[:,3].sum(),whole=int(((cert[:,2]==1)&(cert[:,3]==1)).sum()),
       two=int(((cert[:,2]==2)&(cert[:,3]==1)).sum()),more=int(((cert[:,2]>2)&(cert[:,3]==1)).sum()))
    return row,dict(panel=g,**digest([out]))


if __name__=='__main__':
    with ProcessPoolExecutor(3)as ex:d=list(ex.map(design,CONFIG))
    tab(663,'components',[v for v,q in d])
    tab(663,'seal',[q for v,q in d])
