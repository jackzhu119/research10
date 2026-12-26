"""S332. The cost of treating an order that was played twice as two new draws.

All estimands compare physical displays across rates. A repeated script has
the same order of images and orientations. Task indicators need not match.
No individual decisions, accuracy or response times enter either estimator.
"""
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
import pandas as pd
from measure_source import BASE,ROOT
from stats_common import describe,holm

TIME=np.arange(-400,600,40)
A=(-120,0);B=(40,160);POST=(80,240);PRE=(-200,0)
WINDOWS={'prior':(A,B),'transpose':(B,A),'post':(POST,POST),'pre':(PRE,PRE)}
def window(w):
    mask=(TIME>=w[0])&(TIME<w[1])
    assert mask.sum()*40==w[1]-w[0]
    return mask

def paired(d):
    y=d['stimulus'];u=d['index'].reshape(-1,120)
    s=d['soa_ms'][u[:,0]]
    i=u[s==200];j=u[s==50]
    table={tuple(y[r]):r for r in j}
    assert len(table)==len(i)==len(j)==60
    k=np.stack([table[tuple(y[r])]for r in i])
    assert np.all(i[:,0]!=k[:,0])and np.array_equal(y[i],y[k])
    assert np.array_equal(d['variant'][i],d['variant'][k])
    cells=y[i].astype(int)*8+d['variant'][i]
    assert np.array_equal(np.bincount(cells.ravel()),np.full(480,15))
    target=d['target'][i]|d['target'][k]
    near=target.copy()
    for a in [1,2]:
        near[:,a:]|=target[:,:-a];near[:,:-a]|=target[:,a:]
    return i,k,cells,near

def classifier(z):
    c,g,n=np.unique(z,return_inverse=True,return_counts=True)
    g=g.reshape(-1)
    Q=csr_matrix((1./n[g],(g,np.arange(len(g)))),shape=(len(c),len(g)))
    return c,g,n,Q
def project(Y,indicators):
    """Projection off several categorical factors, via alternating means.

    Verify every normal equation, including nonorthogonal and nested
    factors. The tolerance is numerical only.
    """
    m=Y.shape
    x=np.array(Y,dtype=float,order='C',copy=True).reshape(m[0],-1)
    groups=[classifier(z)[1:]for z in indicators]
    size=max(1.,np.abs(x).max())
    for sweep in range(200):
        residual=0.
        for g,n,Q in groups:
            a=Q@x
            residual=max(residual,np.abs(a).max())
            x-=a[g]
        if residual<=1.e-11*size:break
    assert max(np.abs(q@x).max()for _,_,q in groups)<2.e-10*size
    return x.reshape(m)
def covariance(x,y):
    a=x.transpose(1,0,2).reshape(x.shape[1],-1)
    b=y.transpose(1,0,2).reshape(y.shape[1],-1)
    return a@b.T/a.shape[-1]

def raw(x,y,cells):
    """Same-script minus mean of all other members of the same cell."""
    _,g,n,q=classifier(cells)
    if n.min()<2:raise ValueError('no alternative')
    m=(q@y.reshape(len(y),-1))[g].reshape(y.shape)
    weight=n[g,None,None]
    other=(m*weight-y)/(weight-1)
    z=covariance(x,y)-covariance(x,other)
    x0=x-(q@x.reshape(len(x),-1))[g].reshape(x.shape)
    y0=y-m
    z2=covariance(x0,y0*(weight/(weight-1)))
    np.testing.assert_allclose(z,z2,rtol=2.e-10,atol=1.e-10)
    return z,x0,y0

def averages(x,y,labels,n):
    c,g,counts,Q=classifier(labels)
    assert np.array_equal(c,np.arange(n))
    a=[]
    for d in (x,y):
        u=(Q@d.reshape(len(d),-1)).reshape(len(c),*d.shape[1:])
        a.append(u-u.mean(0))
    return *a,int(min(counts))

def measures(x,y,cells,keep):
    streams,pos=np.indices(cells.shape)
    valid=keep.copy()
    # Cells with no counterfactual would make the raw estimate undefined.
    # Verify availability directly instead of removing more events.
    a=x[valid];b=y[valid];c=cells[valid]
    z,x0,y0=raw(a,b,c)
    yield 'matched',z,x0,y0,len(c),np.min(np.bincount(c))
    ind=[c,streams[valid],pos[valid]]
    x0=project(a,ind);y0=project(b,ind)
    yield 'adjusted',covariance(x0,y0),x0,y0,len(c),np.min(np.bincount(c))
    del a,b,x0,y0
    ids=cells//8
    valid[:,[0,-1]]=False
    splits={};mincounts=[]
    for split in [0,1]:
        sel=valid&((streams%2)==split)
        ind=[cells[sel],streams[sel],pos[sel]]
        u=project(x[sel],ind);v=project(y[sel],ind)
        for label,delta in [('preceding',1),('following',-1)]:
            l=np.roll(ids,delta,axis=1)[sel]
            a,b,m=averages(u,v,l,60)
            mincounts.append(m)
            splits[split,label]=(a,b)
    for label in ['preceding','following']:
        a,b=splits[0,label];u,v=splits[1,label]
        xx=np.concatenate([a,u]);yy=np.concatenate([v,b])
        yield label,covariance(xx,yy),xx,yy,valid.sum(),min(mincounts)

def score(d,j):
    i,k,c,target=paired(d)
    q=d['series'].astype(float);q-=q.mean(axis=-1,keepdims=True)
    x=q[i];y=q[k];del q
    matrices={};rows=[]
    for subset,keep in [('all',np.ones_like(target)),('removed',~target)]:
        for label,z,a,b,n,m in measures(x,y,c,keep):
            matrices[subset+'_'+label]=z
            for tag,(s,t)in WINDOWS.items():
                u=window(s);v=window(t)
                value=z[np.ix_(u,v)].mean()
                xs=a[:,u].mean(1);ys=b[:,v].mean(1)
                norm=np.sqrt(np.mean(xs**2)*np.mean(ys**2))
                corr=np.mean(xs*ys)/norm
                if label!='matched':np.testing.assert_allclose(corr,value/norm,atol=1.e-11)
                rows.append(dict(person=j,subset=subset,model=label,window=tag,
                    excess=value,corr=corr,scale=norm,n=n,smallest=m))
    return rows,matrices

def summarize(t,maps,out):
    key=['subset','model','window']
    agg=t.groupby(key).agg(people=('person','nunique'),events=('n','sum'),minimum=('smallest','min'),
        mean=('excess','mean'),median=('excess','median'),sd=('excess','std'),
        positive=('excess',lambda a:(a>0).sum()),mean_corr=('corr','mean'))
    assert agg.people.eq(16).all()
    agg.to_csv(out/'contrasts.csv')
    v=t.query('subset=="all"').pivot(index='person',columns=['model','window'],values='excess')
    def p(k):return v[k,'prior']
    comps=dict(raw=p('matched'),adjusted=p('adjusted'),
          asymmetry=p('adjusted')-v['adjusted','transpose'],
          preceding=p('preceding'),specificity=p('preceding')-p('following'))
    tests=pd.DataFrame([dict(contrast=k,**describe(x))for k,x in comps.items()])
    tests['holm_sign_p']=holm(tests.sign_p)
    tests.to_csv(out/'tests.csv',index=False)
    print(tests[['contrast','estimate','lo','hi','positive','negative','holm_sign_p']].round(7).to_string(index=False))
    timing=[]
    for key in maps[0]:
        x=np.stack([d[key]for d in maps])
        for a,s in enumerate(TIME):
            for b,t in enumerate(TIME):
                z=x[:,a,b]
                timing.append(dict(model=key,start5=s,start20=t,mean=z.mean(),median=np.median(z),sd=z.std(ddof=1),positive=(z>0).sum()))
    pd.DataFrame(timing).to_csv(out/'surface.csv',index=False)
def run():
    assert (ROOT.parent/'scratch/drive/jobs/Views-on004252-331.reassembled').is_file()
    dst=BASE/'s332out';dst.mkdir(exist_ok=True)
    out=ROOT/'results/S332';out.mkdir(exist_ok=True)
    t=[];maps=[]
    for j in range(1,17):
        with np.load(BASE/f's331features/s330-on004252-{j:02}/record-0.npz',allow_pickle=False)as d:
            r,m=score(d,j)
        t.extend(r);maps.append(m);np.savez_compressed(dst/f'surface-{j}.npz',**m)
    t=pd.DataFrame(t);t.to_csv(dst/'scores.csv',index=False)
    summarize(t,maps,out)
if __name__=='__main__':run()
