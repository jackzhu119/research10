"""S318. Real speech panels under deliberate paired batch interventions."""
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
from functools import lru_cache
from uci_source import ROOT,BASE
from spectral_bridge import gram_values,center
from null_variance import score,lifts
from design_area import prepare,contexts,actual,evaluate
from context_estimator import grid
from crossed_simplex import plan,run_plan
from crossed_balance import balanced,balanced_estimate
from stats_common import describe,holm

def rng(*keys):
    b='/'.join(str(v)for v in ('S318',)+keys).encode()
    return np.random.default_rng(int.from_bytes(sha256(b).digest()[:8],'big'))
def windows(n,i):
    p=rng(i,'layout').permutation(n)
    return np.stack([np.roll(p,j)[:9]for j in range(n if n>9 else 1)])
def pairs(i):
    with np.load(BASE/f's318voice/panel-{i}.npz',allow_pickle=False)as z:
        keys=z['index'];waves=z['data']
    for (j,r),q in zip(keys,waves,strict=True):
        for k,h in enumerate(windows(q.shape[1],i)):
            v=np.ascontiguousarray(q[:,h]/np.sqrt(q.shape[2]))
            yield (int(j),int(r),k),v
@lru_cache(None)
def setup():
    A,C=contexts(*grid(3,3))
    L=(C/3)@np.linalg.pinv(A)
    f=prepare(A,C/3)
    S=plan(3,3,2)
    R=balanced(3,3,2)
    return A[:,9:],L,f,S,R
def from_gram(G,f):
    """Efficient implementation of S315 for feature-rich panels."""
    u,w=np.triu_indices(9,1);z=np.zeros(len(G))
    for i,j,h,P,v in f:
        a=G[:,i,h]@P.T;b=G[:,j,h]@P.T
        z+=(a[:,u]*b[:,w]-a[:,w]*b[:,u])@v
    return z
def ordinary(G):
    P=np.eye(9)-1/9
    return gram_values(P@G[:,:9,9:]@P)[:,4]
def models(Y):
    H,L,f,S,R=setup()
    G=Y@Y.transpose(0,2,1)
    P=np.eye(9)-1/9
    d=lifts(P@G[:,:9,9:]@P,P@G[:,:9,:9]@P,P@G[:,9:,9:]@P)
    fit=L@G@L.T
    product=(fit.trace(axis1=1,axis2=2)**2-np.sum(fit*fit,(1,2)))*.5
    return dict(ordinary=score(d,9,'area',0),corrected=score(d,9,'area'),
             plugin=product,joint=from_gram(G,f),one=run_plan(Y,S),balanced=balanced_estimate(Y,R))
def batch(i,keys,waves):
    p=waves.shape[-1]
    W=waves[:,:2].reshape(len(keys),18,p)
    held=waves[:,2:].reshape(len(keys),18,p)
    ref=ordinary(held@held.transpose(0,2,1))
    e=(center(waves[:,:2])**2).sum((1,2,3))/18
    assert np.min(e)>0
    Z=np.stack([rng(i,*key,'batch').standard_normal((6,p))for key in keys])
    offsets=setup()[0]@Z*np.sqrt(e[:,None,None]/p)
    natural=models(W)
    out=[]
    for a in [0.,1.,4.]:
        r=natural if not a else models(W+a*offsets)
        r['known']=natural['ordinary']
        for k,v in r.items():
            c=np.abs(v-natural[k])/e**2
            if k in ['one','balanced','plugin']:
                np.testing.assert_allclose(c,0,atol=1e-9)
            delta=(v-ref)/e**2
            for (j,l,b),x,y,z,t,s in zip(keys,delta,c,v,ref,e,strict=True):
                out.append(dict(source=i,unit=j,rep=l,layout=b,
                         level=a,method=k,loss=x*x,error=x,invariance=y,value=z,reference=t,scale=s))
    return pd.DataFrame(out)
def run(i):
    Q=list(pairs(i))
    rows=[]
    for j in range(0,len(Q),32):
        h=Q[j:j+32];keys=[u[0]for u in h]
        rows.append(batch(i,keys,np.stack([q[1]for q in h])))
    z=pd.concat(rows,ignore_index=True)
    assert len(z)==len(Q)*21 and np.isfinite(z.select_dtypes('number').values).all()
    return z
def collect():
    if not (ROOT.parent/'scratch/drive/jobs/UCI-Panels-318.reassembled').is_file():raise FileNotFoundError('Drive receipt')
    v=BASE/'s318out';v.mkdir(exist_ok=True)
    d=ROOT/'results/S318'
    allz=[]
    for i in (152,128,195,54):
        x=run(i)
        x.to_csv(v/f'scores-{i}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
        allz.append(x);print(i,len(x),'computed',flush=True)
    z=pd.concat(allz,ignore_index=True)
    u=z.groupby(['source','unit','level','method']).agg(risk=('loss','mean'),bias_proxy=('error','mean'),
                changes=('invariance','max'),panels=('loss','size')).reset_index()
    a=u.groupby(['source','level','method']).agg(risk=('risk','mean'),median=('risk','median'),
        signed_difference=('bias_proxy','mean'),maximum_change=('changes','max'),layouts=('panels','sum'),units=('unit','size')).reset_index()
    a.to_csv(d/'risk.csv',index=False)
    print(a.pivot(index=['source','level'],columns='method',values='risk').round(7).to_string())
    stats=[]
    for lev,original,new in [(0,'ordinary','corrected'),(1,'joint','balanced')]:
        g=u[(u.source==152)&(u.level==lev)].pivot(index='unit',columns='method',values='risk')
        assert len(g)==15
        stats.append(dict(source=152,level=lev,original=original,new=new,**describe(g[original]-g[new])))
    s=pd.DataFrame(stats)
    s['holm_sign_p']=holm(s.sign_p)
    s.to_csv(d/'tests.csv',index=False)
    print(s[['level','original','new','estimate','positive','negative','holm_sign_p']].to_string(index=False))
def test_gram():
    r=rng('unit-test')
    for p in (3,11,68):
        Y=r.normal(size=(10,18,p))
        a=models(Y)
        _,L,fit,_,_=setup()
        np.testing.assert_allclose(a['joint'],evaluate(fit,Y),atol=1e-10)
        np.testing.assert_allclose(a['plugin'],actual(L@Y),atol=1e-10)
        np.testing.assert_allclose(a['ordinary'],ordinary(Y@Y.transpose(0,2,1)),atol=1e-10)
if __name__=='__main__':test_gram();collect()

