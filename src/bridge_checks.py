"""S307. Algebraic identities on ordered stimuli and controlled departures."""
from itertools import combinations,permutations,product
from pathlib import Path
import pandas as pd
import sympy as sy
import numpy as np
from spectral_bridge import center,gram_values,values,direct,paired
from spectral_boundary import moments4
from response_area import exterior
from compound_noise import wedge,excess
out=Path(__file__).resolve().parents[1]/'results/S307'
def independent_basis():
    # 3 witnesses for every n>=4 via padding centered four-row arrays.
    a=[[[1,0],[-1,0],[0,0],[0,0]],[[1,0],[-1,0],[1,0],[-1,0]],[[1,0],[-1,0],[0,1],[0,-1]]]
    n=sy.symbols('n')
    rows=[]
    for q in a:
        z=sy.Matrix(q)
        g=z*z.T
        rows.append([sy.trace(g)**2/n**2,sy.trace(g*g)/n**2,sum(s*s for s in g.diagonal())/n])
    det=sy.factor(sy.Matrix(rows).det())
    assert sy.simplify(det*n**5).is_number and det!=0
    print('basis',det)
    # Under an arbitrary linear combination canceling the one-row
    # fourth degree is the only forbidden direction at two runs.
def check():
    rng=np.random.default_rng(307)
    rows=[]
    for n in range(4,11):
        errors=[]
        for _ in range(30):
            x,y=rng.normal(size=(2,n,5))
            g=center(x)@center(y).T
            l=direct(g)
            calc=values(x,y)
            errors.append([abs(l-calc[-1]),max(abs(calc-gram_values(g)))])
        rows.append(dict(n=n,samples=len(errors),max_error=np.max(errors)))
    q=pd.DataFrame(rows);q.to_csv(out/'quadruples.csv',index=False)
    assert q.max_error.max()<1.e-11
    x=rng.normal(size=(5,3));y=rng.normal(size=(5,3));g=center(x)@center(y).T
    a=np.array([paired(g[np.ix_(v,v)])for v in permutations(range(5))])
    np.testing.assert_allclose(a.mean(),direct(g),atol=1.e-12)
def finite():
    rng=np.random.default_rng(777307)
    rows=[]
    for n in [4,5,8]:
        y=center(rng.normal(size=(n,3)))
        v=rng.normal(size=(2,n,3))
        h=np.array(list(product([-1,2],repeat=2*n))).reshape(-1,2,n,1)
        p=np.prod(np.where(h<0,2/3,1/3),axis=(1,2,3))
        a,b=np.moveaxis(y+h*v,1,0)
        moment=values(a,b)
        target=values(y,y)
        diff=p@moment-target
        assert max(abs(diff[[0,4,5]]))<1.e-10
        rows.append(dict(n=n,support=len(p),power=target[2],fixed_bridge=target[5],
             squared_bias=diff[1],power_bias=diff[2],diag_bias=diff[3],area_bias=diff[4],bridge_bias=diff[5]))
    q=pd.DataFrame(rows);q.to_csv(out/'discrete.csv',index=False)
    print(q.round(5).to_string(index=False))
def simulate():
    rng=np.random.default_rng(8307)
    rows=[];n=8;k=5
    for shape in ('constant_energy','radial','unequal'):
        for condition in ('fixed','iid'):
            for noise in ('clean','independent','reversible','antisymmetric','reused'):
                vals=[];known=[]
                A=center(rng.normal(size=(n,k)))
                A/=np.linalg.norm(A)
                B=center(rng.normal(size=(n,3)))
                B/=np.linalg.norm(B)
                U=rng.normal(size=(3,k));V=rng.normal(size=(3,3))
                for _ in range(40):
                    r=500
                    def draw(batch):
                        a=rng.normal(size=(batch,n,k))
                        if shape=='constant_energy':return a*np.sqrt(k)/np.linalg.norm(a,axis=-1,keepdims=True)
                        if shape=='radial':return a*rng.choice([0.,2.],size=(batch,n,1),p=[.75,.25])
                        return a*np.array([np.sqrt(k),0,0,0,0])
                    if condition=='fixed':
                        # Different finite panels drawn before each independent
                        # group, always scored against their own fixed truth.
                        x=np.broadcast_to(draw(1),(r,n,k))
                    else:x=draw(r)
                    m=np.broadcast_to(x[:,None],(r,4,n,k))
                    if noise=='clean':e=np.zeros_like(m)
                    elif noise=='independent':e=rng.exponential(size=m.shape)-1
                    elif noise=='reversible':e=B@rng.normal(size=(r,4,3,3))@U
                    elif noise=='antisymmetric':e=np.sqrt(n*k)*rng.normal(size=(r,4,1,1))*A
                    elif noise=='reused':e=rng.normal(size=(r,1,n,k))
                    d=center(m+e)
                    q=moments4(d)
                    est=values(d[:,0],d[:,1])
                    z=values(x,x)
                    e3=exterior(d[:,0],d[:,1],3)[:,3]
                    t3=exterior(center(x),d=3)[:,3]
                    b=excess(d)
                    b0=np.sum(wedge(A)**2)*k*k if noise=='antisymmetric'else 0.
                    vals.append(np.column_stack([q[:,2]-z[:,2],q[:,3]-z[:,4],q[:,5]-z[:,2],q[:,6]-z[:,4],
                        q[:,3]-q[:,6],b,b-b0,est[:,5]-z[:,5],est[:,5]-z[:,2],e3-t3,
                        est[:,5]-(k*k if shape=='unequal'else k)]))
                v=np.vstack(vals)
                for j,key in enumerate(['power2','area2','power4','area4','area_gap','contrast','contrast_sub',
                                       'bridge_fit','bridge_vs_fixed_power','third_area','bridge_vs_population']):
                    g=v[:,j];se=g.std(ddof=1)/np.sqrt(len(g))
                    # The fixed batches have only 40 independent stimulus
                    # panels, so their standard errors use batches.
                    if condition=='fixed':se=g.reshape(40,-1).mean(1).std(ddof=1)/np.sqrt(40)
                    rows.append(dict(shape=shape,design=condition,noise=noise,stat=key,n=len(g),
                            mean=g.mean(),sd=g.std(ddof=1),se=se,z=g.mean()/se if se>1.e-10 else np.nan))
    q=pd.DataFrame(rows);q.to_csv(out/'departure.csv',index=False)
    print(q[(q['shape']=='radial')&(q.design=='iid')].pivot(index='noise',columns='stat',values='mean').round(3).to_string())
if __name__=='__main__':
    out.mkdir(exist_ok=True)
    independent_basis();check();finite();simulate()
