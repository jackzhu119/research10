"""S537. Simulate raw independent sample vectors, then cut and fit normally."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import ROOT,tab
from forecast_centroids import OUT,GRID,MODES,CASE,check,design,panels,contrasts
from centroid_null import kernel
from typing_packets import digest
from rotation_decomposition import save

DRAWS=256
BATCH=4


def project(raw,n,test=False):
    """Eight independent white channels per continuous command."""
    R,G,length,d=raw.shape
    edges=GRID-GRID[0]
    t=np.arange(n)*64
    assert length==t[-1]+edges[-1] and d==8
    cs=np.empty((R,G,length+1,d))
    cs[:,:,0]=0
    np.cumsum(raw,axis=2,out=cs[:,:,1:])
    post=np.zeros((R,G,n,d));pre=np.zeros_like(post)
    for j,(a,b)in enumerate(zip(edges,edges[1:])):
        w=(cs[:,:,t+b,:]-cs[:,:,t+a,:])/(b-a)
        if j<4:pre+=w/4
        else:post+=w/12
    corrected=post-pre
    if test:
        windows=raw[0,0,t[:,None]+np.arange(edges[-1])]
        for v,base in [(corrected,True),(post,False)]:
            alt=np.einsum('nsd,s->nd',windows,kernel(GRID,base))
            np.testing.assert_allclose(alt,v[0,0],rtol=0,atol=3.e-13)
    arr=np.stack([corrected,post],0)
    return (arr-arr.mean(axis=-1,keepdims=True)).reshape(2,R,G*n,d)


def rank(x,requests):
    score=np.zeros((len(x),x.shape[1],len(requests)))
    # Fit a direction from training trials only. No clock information supplied.
    for j,split in enumerate(requests):
        den=0
        for f,w,i,l in split:
            v=w.ravel()
            center=x[:,:,v>0,:].mean(2)-x[:,:,v<0,:].mean(2)
            z=np.einsum('brnd,brd->brn',x,center)
            a=z[:,:,i];b=z[:,:,l]
            score[:,:,j]+=((a>b)+.5*(a==b)).sum(2)
            den+=len(i)
        score[:,:,j]/=den
    return score


def simulate(r):
    t,y,x,p,b,masks=panels(r)
    rng=np.random.default_rng([537,r['index']])
    jobs=[list(contrasts(y,p,b,masks,q))for q in MODES]
    data=rank(x[None,None],jobs)[0,0]
    G,n=y.shape
    length=64*(n-1)+GRID[-1]-GRID[0]
    draws=np.empty((2,DRAWS,len(jobs)))
    for j in range(0,DRAWS,BATCH):
        raw=rng.standard_normal((BATCH,G,length,8))
        views=project(raw,n,j==0)
        draws[:,j:j+BATCH]=rank(views,jobs)
    save(OUT/'draws'/f"{r['index']:03d}.npz",real=data,auc=draws,methods=np.array(MODES),
              names=np.array(CASE[:2]),seed=np.array([537,r['index']]),batch=np.array(BATCH))


def summary():
    rows=[]
    for r in design():
        with np.load(OUT/'draws'/f"{r['index']:03d}.npz")as d:
            for j,m in enumerate(d['methods']):
                row=dict(task=r['task'],person=r['person'],mode=m,real=d['real'][j])
                for u,name in enumerate(d['names']):
                    rows.append(dict(**row,feature=name,values=d['auc'][u,:,j]))
    out=[];actual=[]
    planned=pd.read_csv(OUT/'forecast.csv')
    df=pd.DataFrame(rows)
    for (task,mode,key),g in df.groupby(['task','mode','feature']):
        h=planned[(planned.task==task)&(planned['mode']==mode)&(planned.feature==key)]
        np.testing.assert_array_equal(h.person,g.person)
        w=h.expected.mean()
        sampled=np.stack(g['values']).mean(0)
        s=sampled.std(ddof=1)/np.sqrt(DRAWS)
        err=sampled.mean()-w
        out.append(dict(task=task,mode=mode,feature=key,people=len(g),draws=DRAWS,pairs=h.pairs.sum(),expected=w,
                   observed=sampled.mean(),mcse=s,error=err,standardized=err/s))
        if key=='baseline':
            actual.append(dict(task=task,mode=mode,people=len(g),pairs=h.pairs.sum(),observed=g.real.mean()))
    tab(537,'checks',out);tab(537,'actual',actual)
    table=pd.DataFrame(out)
    print(table[table['mode']=='event'].round(6).to_string(index=False))
    print('max standardized discrepancy',table.standardized.abs().max(),flush=True)
    tab(537,'simulated',[digest(list((OUT/'draws').glob('*.npz')))])


def run():
    check()
    assert digest(list((OUT/'forecast').glob('*.npz'))+[OUT/'forecast.csv'])==pd.read_csv(ROOT/'results/S537/seal.csv').iloc[0].to_dict()
    with ProcessPoolExecutor(3)as pool:
        for n,_ in enumerate(pool.map(simulate,design()),1):
            if n%4==0:print('raw simulations',n,flush=True)
    summary()


if __name__=='__main__':run()
