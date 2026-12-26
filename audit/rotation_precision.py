"""S418 numerical sensitivity. Reprocess ill-conditioned recordings using thin SVD.
Drive archives are read, never modified. All raw records are hash-checked.
"""
import hashlib,zipfile,re
import numpy as np
from scipy.linalg import svd
import pandas as pd
from first_order import BASE,tab
from drive_pack import verify
from erp_extract import chunks,parse_speier
from rotation_decomposition import extract,profile,preprocess,whiten,smooth,weights,HOME,OUT
from timing_transfer import score


def stable(x):
    v=preprocess(x)
    u=v.reshape(-1,v.shape[-1])
    Q,d,_=svd(u,full_matrices=False,lapack_driver='gesvd')
    keep=d>d[0]*np.sqrt(np.finfo(float).eps*len(d))
    z=(Q[:,keep]*np.sqrt(len(Q))).reshape(*v.shape[:2],-1)
    assert z.shape==whiten(v)[0].shape
    a=profile(z,smooth(70),140)
    return a,dict(rank=keep.sum(),kappa=(d[0]/d[keep][-1])**2)


def audit():
    raw={}
    for f in (BASE/'validation/metric418').glob('*.zip'):
        meta=verify(f)
        with zipfile.ZipFile(f)as z:
            for item in meta['items']:
                assert item['length']==item['bytes']
                raw[item['source']]=z.read(item['member'])
    rows=[]
    w,v=weights(6)
    for j,indices in ((1,[16]),(2,[1,4])):
        tag='SP-%02d'%j
        for i in indices:
            item=chunks('SP',j)[i]
            path=item['path']
            b=raw['s380raw/'+tag+'/'+path]
            assert hashlib.sha256(b).hexdigest()==item['sha256']
            person=int(re.search(r'Subject_(\d+)_',path)[1])
            signal,obs,labels=parse_speier(b)
            key=tag+'-%03d'%i
            with np.load(HOME/(key+'.npz'))as a:profile1=a['X']
            n=0
            def replay(trial,t,u,step,S,shift,white,R):
                nonlocal n
                p=profile1[n,0];q=profile1[n,1]
                n+=1
                np.testing.assert_allclose(extract(S,70),p,rtol=1.e-10,atol=1.e-10)
                np.testing.assert_allclose(extract(shift,70),q,rtol=1.e-10,atol=1.e-10)
                a,s=stable(S);h,r=stable(shift)
                np.testing.assert_allclose(a[0],h[0],rtol=1e-7,atol=1e-7)
                orig=np.max(abs(p[0]-q[0]))
                same=all((p[0]@e).argmax()==(q[0]@e).argmax()==(a[0]@e).argmax()==(h[0]@e).argmax()for e in (w,v))
                assert same
                rows.append(dict(source=key,index=n-1,legacy_error=orig,svd_error=np.max(abs(a[0]-h[0])),
                       compared=np.max(abs(a[0]-p[0])),agreed=int(same),**s))
            score('SP',b,obs,labels,person,tag,i,replay=replay)
            assert n==len(profile1)
    out=pd.DataFrame(rows)
    out.to_csv(OUT/'conditioning.csv',index=False)
    summary=[]
    for case,m in [('all_rechecked',out),('outside_legacy_absolute',out[out.legacy_error>1.e-7])]:
        summary.append(dict(subset=case,n=len(m),maximum_gram_condition=m.kappa.max(),minimum_rank=m['rank'].min(),
           old_max_error=m.legacy_error.max(),svd_max_error=m.svd_error.max(),between_methods_max=m.compared.max(),
           winners_agree=m.agreed.sum()))
    tab(418,'precision',summary)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__=='__main__':audit()
