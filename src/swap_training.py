"""S536. Exact stimulus-count matching between contact and noncontact training."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from panel_native import runs,segment
from pool_quota import DATA
from native_pair_bias import OUT as ORIGINAL,DESIGN,TAGS,design
from verify_native_bias import verify
from rotation_decomposition import save
from typing_packets import digest
from prompt_calibration import calibrate
from won_blind import log_odds

OUT=BASE/'s536out'
DRAWS=32


def native():
    verify()
    store={}
    for r in runs(BASE):
        if r.tag not in TAGS:continue
        _,ids=segment(r.codes,r.trial,r.rep)
        key=f'{r.tag}-{r.person:02d}-{r.run:02d}.npz'
        for i,b in enumerate(ids):store[key,i]=b
    d=pd.read_csv(DATA/'panel.csv')
    for item in design():
        index=item['index']
        f=f'{index:03d}.npz'
        book=d[(d.tag==item['task'])&(d.person==item['person'])]
        order=np.stack([store.pop((row.source,row.trial))for row in book.itertuples()])
        with np.load(DESIGN/'physical'/f)as z:rank=z['rank'];y=z['y']
        g=rank//order.shape[1]
        stratum=g*12+order.ravel()[rank]
        assert np.all((order>=0)&(order<12))
        assert np.all(np.bincount(stratum)==order.shape[1]//12)
        role=np.bincount(stratum,weights=y.ravel()[rank])
        assert (np.isin(role,[0,order.shape[1]//12])).all()
        save(OUT/'keys'/f,group=g,stratum=stratum)
    assert not store


def matching(stratum,held,edges,seed):
    """Sample maximal one-to-one substitutions independently in each stratum."""
    i,j=edges.T
    contact=np.zeros(len(stratum),bool)
    contact[i[held[j]]]=True;contact[j[held[i]]]=True
    contact&=~held
    clean=~(contact|held)
    near=np.bincount(stratum[contact],minlength=stratum.max()+1)
    far=np.bincount(stratum[clean],minlength=stratum.max()+1)
    size=np.minimum(near,far)
    rng=np.random.default_rng(seed)
    priority=rng.random(len(held))
    priority[clean]+=1
    priority[held]+=2
    # Random order within each group, contacts first, then noncontacts.
    p=np.lexsort((priority,stratum))
    b=np.r_[0,np.cumsum(np.bincount(stratum))[:-1]]
    ord0=np.arange(len(p))-b[stratum[p]]
    matched=np.zeros(len(p),bool)
    matched[p]=ord0<far[stratum[p]]
    assert not (matched&held).any()
    np.testing.assert_array_equal(np.bincount(stratum[matched],minlength=len(far)),far)
    assert (matched&contact).sum()==size.sum()
    assert (matched^clean).sum()==2*size.sum()
    return clean,matched


def fit(x,y,train,query,e):
    """A single train-only feature per query. The graph contains no self-loops."""
    a,b=e[:,:2].T
    hit=np.zeros(len(y),bool)
    pos=np.zeros(len(y),bool)
    pos[train]=y[train]
    hit[a[pos[b]]]=True;hit[b[pos[a]]]=True
    w,err=calibrate(x[train],y[train])
    beta=log_odds(y[train],~hit[train])
    z=x[query]@w
    return np.c_[z,z+beta*(~hit[query]),~hit[query]],w,beta,err


def load(i):
    f=f'{i:03d}.npz'
    with np.load(OUT/'keys'/f)as a:g=a['group'];stratum=a['stratum']
    with np.load(ORIGINAL/'learn'/f)as a:x=a['x'];y=a['y'];p=a['part']
    with np.load(ORIGINAL/'purge'/f)as a:links=a['links']
    with np.load(ORIGINAL/'graph'/f)as a:known=a['recorded']
    return g,stratum,x,y,p,links,known


def predict(i):
    g,stratum,x,y,p,links,graph=load(i)
    f=f'{i:03d}.npz'
    n=len(y)
    head=np.full((DRAWS+1,n,3),np.nan)
    local=np.full((2,n,3),np.nan)
    sub=np.full((DRAWS+1,5,n),False)
    coef=np.full((DRAWS+1,5,x.shape[1]+2),np.nan)
    stats=[];outer=[]
    for h in range(5):
        te=p==h
        assert te.any()
        for j in range(DRAWS):
            clean,alt=matching(stratum,te,links,[536,i,h,j])
            sub[j+1,h]=alt
            if not j:sub[0,h]=clean
            else:np.testing.assert_array_equal(sub[0,h],clean)
        a,b=links.T
        for k,tr in enumerate(sub[:,h]):
            output,w,beta,err=fit(x,y,tr,te,graph)
            head[k,te]=output
            coef[k,h]=np.r_[w,beta,err]
            cross=np.sum(te[a]&tr[b])+np.sum(te[b]&tr[a])
            assert (tr&te).sum()==0 and tr.sum()==clean.sum()and y[tr].sum()==y[clean].sum()
            stats.append([h,k,tr.sum(),y[tr].sum(),te.sum(),(tr&~clean).sum(),cross])
        for command in np.unique(g[te]):
            here=g==command
            q=te&here
            for k,select in enumerate(sub[:2,h]):
                tr=(~te&~here)|(here&select)
                output,w,beta,err=fit(x,y,tr,q,graph)
                local[k,q]=output
                outer.append([h,command,k,int(tr.sum()),int(y[tr].sum()),q.sum(),beta,err])
    assert np.isfinite(head).all()and np.isfinite(local).all()and np.isfinite(coef).all()
    with np.load(ORIGINAL/'scores'/f)as a:
        np.testing.assert_allclose(head[0,:,0],a['purged'][:,0],atol=1.e-12,rtol=1.e-12)
        np.testing.assert_allclose(head[0,:,1],a['purged'][:,3],atol=1.e-12,rtol=1.e-12)
    save(OUT/'scores'/f,head=head,local=local,sub=sub,coef=coef,stats=np.array(stats),outer=np.array(outer))


def run():
    native()
    items=[r['index']for r in design()]
    with ProcessPoolExecutor(3)as p:
        for k,_ in enumerate(p.map(predict,items),1):
            if k%7==0:print('matched',k,flush=True)
    tab(536,'data',[digest(list((OUT/'keys').glob('*.npz')))])
    z=digest(list((OUT/'scores').glob('*.npz')))
    tab(536,'seal',[z]);print(z)


if __name__=='__main__':run()
