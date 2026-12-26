"""S308. Compare finite condition geometry on fixed pairs and separate repeated trials."""
from itertools import combinations
from hashlib import sha256
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from spectral_bridge import values,gram_values,bridge,paired,center
from measure_source import contents,BASE,ROOT
from measure_layout import mouse,eeg

PAIRS=list(combinations(range(4),2))
GROUPS=('images32','angles32','images2800','things','nist')
def seed(g,j,tag):
    return int.from_bytes(sha256(('306--'+g+'--'+str(j)+'--'+tag).encode()).digest()[:8],'big')
def order_scores(gram,indices):
    """Mean over observed pairs within each block for each stimulus order."""
    g=np.asarray(gram)
    n=g.shape[-1]//2*2
    m=len(g);o=[]
    # Bound storage for large panels, including the 2800-image recordings.
    for v in indices:
        a,b=v[:n:2],v[1:n:2]
        x=.5*(g[:,a[:,None],a]+g[:,b[:,None],b]-g[:,a[:,None],b]-g[:,b[:,None],a])
        y=(np.einsum('rij,rji->r',x,x)-(x.diagonal(axis1=1,axis2=2)**2).sum(1))
        o.append(y.mean()/((n//2)*(n//2-1)))
    return np.asarray(o)

def quartets(x,orders=None):
    """All input arrays have four panels of n conditions by p features."""
    y=center(x)
    n,k=y.shape[1:]
    Z=y.reshape(4*n,k)
    g=(Z@Z.T).reshape(4,n,4,n).transpose(0,2,1,3)
    pairedviews=np.stack([g[i,j]for i,j in PAIRS])
    estimates=gram_values(pairedviews)
    q,powA,powB,D,e2,b2=estimates.mean(0)
    A4=[];B4=[];D4=[];skew=[]
    for ix,((i,j),(a,b))in enumerate(zip(PAIRS[:3],PAIRS[::-1])):
        assert len({i,j,a,b})==4
        u=g[i,j];v=g[a,b]
        A4.append(u.trace()*v.trace()/(n*n))
        B4.append(np.sum(u*(v+v.T))/(2*n*n))
        D4.append(u.diagonal()@v.diagonal()/n)
        skew.append(gram_values(.5*(g[i,a]-g[i,b]-g[j,a]+g[j,b]))[4])
    a,b,d=map(np.mean,(A4,B4,D4))
    e=(a-b)/2
    lev=np.mean([g[i,i].trace()for i in range(4)])/n
    l=bridge(a,b,d,n,b)
    v=dict(trace=q,single=lev,square2=powA,power2=powB,area2=e2,diag2=D,paired2=b2,
        square4=a,power4=b,area4=e,diag4=d,paired4=l,
        gap_square=powA-a,gap_power=powB-b,gap_area=e2-e,gap_estimand=b2-b,
        skew_contrast=np.mean(skew),paired_difference=l-b,
        ordered=np.mean(paired(pairedviews)))
    if orders is None:return v
    return v,order_scores(pairedviews,orders)

def blockset(x,where,ref,seed0):
    n=x.shape[1]
    rng=np.random.default_rng(seed0)
    vals=[];ord_rows=[]
    for j,u in enumerate(where):
        h=np.stack([rng.permutation(n)for _ in range(64)])
        s,a=quartets(x[u],h)
        s.update(random_one=a[0],random_mean=a.mean(),random_sd=a.std(ddof=1),random_range=a.max()-a.min())
        if ref is not None:
            t=ref['paired4']
            s['full_loss']=(s['paired2']-t)**2
            s['one_loss']=np.mean((a-t)**2)
            s['loss_drop']=s['one_loss']-s['full_loss']
            s['order_loss']=(s['ordered']-t)**2
            s['correct_loss']=(s['power4']-ref['power4'])**2
            s['plug_loss']=(s['power2']-ref['power4'])**2
            s['area2_loss']=(s['area2']-ref['area4'])**2
            s['area4_loss']=(s['area4']-ref['area4'])**2
        vals.append(s);ord_rows.append(a)
    return pd.DataFrame(vals),np.asarray(ord_rows)

def group_scores(x,group,j,stage,view,which,ref):
    a,z=blockset(x,which,ref,seed(group,j,stage+'-'+view))
    # Report loss reductions on the matched target, independently of scale.
    d=dict(group=group,number=j,view=view,stage=stage,units=len(x),blocks=len(which),
           n=x.shape[1],p=x.shape[2],**a.mean().to_dict())
    d['ref_area']=ref['area4'];d['ref_power']=ref['power4'];d['ref_paired']=ref['paired4']
    d['ref_square']=ref['square4']
    den=d['single']**2
    assert den>0 and np.isfinite(den)
    for name in ['power2','area2','power4','area4','paired2','paired4','ref_area','ref_power','ref_paired',
             'gap_power','gap_square','gap_area','gap_estimand','skew_contrast','paired_difference','random_sd','ordered']:
        d['scaled_'+name]=d[name]/den
    d['scaled_trace']=d['trace']/d['single']
    for name in ['one_loss','full_loss','order_loss','loss_drop','correct_loss','plug_loss','area2_loss','area4_loss']:
        d['scaled_'+name]=d[name]/(den*den)
    d['area_negative']=(a.area2<0).mean()
    d['loss_reduction']=1-d['full_loss']/d['one_loss'] if d['one_loss']>0 else np.nan
    a.insert(0,'stage',stage);a.insert(0,'view',view)
    return d,a,z
def small(x,group,j,view,path):
    """Fixed first 8B presentations. Keep all held blocks independent of pairing indices."""
    v=np.asarray(x,float)/np.sqrt(x.shape[-1])
    n=len(v);B=n//8
    if group=='nist':
        assert n==12
        v=v[[0,1,2,3,6,7,8,9]]
    if not B:raise ValueError('insufficient physical repeats')
    q=[];blocks=[]
    for stage in ['first','swapped','adjacent']:
        a=np.arange(4*B);b=a+4*B
        if stage=='swapped':a,b=b,a
        idx=a.reshape(4,B).T if stage!='adjacent'else a.reshape(B,4)
        ref=quartets(np.stack([v[h].mean(0)for h in b.reshape(4,B)]))
        d,z,r=group_scores(v,group,j,stage,view,idx,ref)
        q.append(d);blocks.append(z)
        np.save(path/f'{view}-{stage}.npy',r,allow_pickle=False)
    pd.concat(blocks).to_csv(path/f'{view}-blocks.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    return q
def mouse_grid(g,j):
    label,y=mouse(g,j)
    n=2800 if g=='images2800'else 32
    assert label.min()>=1 and label.max()<=n+1
    ix=[np.flatnonzero(label==i)for i in range(1,n+1)]
    x=[v for v in ix if len(v)>=2]
    r=min(map(len,x))if n==32 else 2
    ids=np.stack([a[:r]for a in x],axis=1)
    assert np.unique(ids).size==ids.size
    if n==32 and len(x)!=n:raise ValueError('missing condition')
    info=dict(group=g,number=j,maximum=max(map(len,ix)),minimum=min(map(len,ix)),aligned=r,
              events=len(label),items=n,retained=len(x),gray=int((label>n).sum()),features=y.shape[1],
              observations=sum(map(len,ix)),one_or_fewer=n-len(x),equal_rows=int(np.all(y[ids[0]]==y[ids[1]],axis=1).sum()))
    # Audit physical history and periodic order, before reading context outcomes.
    if not np.isfinite(y).all():raise ValueError('nonfinite')
    for m in [2,3,4,6,8,12]:
        if len(label)%m==0:
            w=label.reshape(m,-1)
            info[f'period{m}']=np.mean(w[1:]==w[0])
    return info,label,ids,y
def two(data,g,j,path):
    x=center(data)/np.sqrt(data.shape[-1]);n=x.shape[1]
    G=x[0]@x[1].T
    a=gram_values(G)
    rng=np.random.default_rng(seed(g,j,'two'))
    u=order_scores(G[None],np.stack([rng.permutation(n)for _ in range(64)]))
    np.save(path/'two.npy',u,allow_pickle=False)
    den=np.sum(x*x)/(2*n)
    return [dict(group=g,number=j,n=n,p=data.shape[-1],single=den,trace=a[0],square2=a[1],
            power2=a[2],diag2=a[3],area2=a[4],paired2=a[5],ordered=paired(G),random_mean=u.mean(),
            random_sd=u.std(ddof=1),scaled_trace=a[0]/den,scaled_power2=a[2]/den**2,
            scaled_area2=a[4]/den**2,scaled_paired2=a[5]/den**2,scaled_gap=(a[5]-a[2])/den**2)]

def nist(path):
    d=pd.read_csv(BASE/'measure-nist/MPC61.DAT',sep=r'\s+',skiprows=50,header=None)
    assert d.shape==(300,9)and not d.isnull().any().any()
    d['order']=np.arange(len(d))
    d=d.sort_values([0,1,2,3,4,'order'])
    keys=[0,1,2]
    assert (d.groupby(keys).size()==6).all()
    arr=d[7].to_numpy().reshape(2,5,5,6).transpose(0,3,1,2).reshape(12,5,5)
    full=values(arr[:6].mean(0)/np.sqrt(5),arr[6:].mean(0)/np.sqrt(5))
    pd.DataFrame([dict(zip(['trace','square2','power2','diag2','area2','paired2'],full))]).to_csv(path/'runs.csv',index=False)
    return arr
def analyze(g,j):
    dst=BASE/f's308-{g}-{j:02}';dst.mkdir(exist_ok=True)
    if g=='nist':
        if not (ROOT.parent/'scratch/drive/jobs/Measurement-Source-306.reassembled').exists():raise FileNotFoundError
        x=nist(dst)
        info=dict(group=g,number=j,events=300,items=5,features=5)
        rows=small(x,g,j,'post',dst)
    elif g=='things':
        x,t,names=eeg(j)
        rows=[];features={}
        for name,start,end in [('post',80,240),('pre',-200,0)]:
            ms=np.rint(t*1000).astype(int)
            h=np.flatnonzero((ms>=start)&(ms<end))
            assert len(h)==(end-start)//10
            v=x[...,h].mean(-1).transpose(1,0,2)
            rows.extend(small(v,g,j,name,dst));features[name]=v
        info=dict(group=g,number=j,events=x.shape[0]*x.shape[1],items=x.shape[0],features=x.shape[2],
                  minimum=x.shape[1],maximum=x.shape[1],channels=' '.join(names))
        np.savez_compressed(dst/'features.npz',names=names,**features)
    else:
        info,label,ids,y=mouse_grid(g,j)
        np.savez_compressed(dst/'sequence.npz',label=label,index=ids)
        data=y[ids]
        if g=='images2800':rows=two(data,g,j,dst)
        else:rows=small(data,g,j,'post',dst)
    pd.DataFrame([info]).to_csv(dst/'design.csv',index=False)
    pd.DataFrame(rows).to_csv(dst/'summary.csv',index=False)
    z=rows[0]
    print(g,j,'coverage',info.get('minimum'),info.get('maximum'),z['n'],z['p'],
          {k:round(z[k],7)for k in ['scaled_trace','scaled_power2','scaled_area2','scaled_paired2','scaled_gap_area','loss_reduction']if k in z},flush=True)
if __name__=='__main__':analyze(sys.argv[1],int(sys.argv[2]))
