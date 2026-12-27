"""S535. Pooled full native Pz overlap plus a held EEG comparator."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from panel_native import runs,segment
from panel_windows import SITES
from erp_extract import eeg_view
from rotation_decomposition import save
from pool_quota import DATA,OUT as SOURCE
from score_pair_exclusion import OUT as DESIGN
from typing_packets import digest
from waveform_overlap import compatible
from varying_overlap import varying
from overlap_exclusion import query_edges
from prompt_calibration import calibrate
from won_blind import log_odds

OUT=BASE/'s535out'
TAGS=['als','matrix','geo']
CASES=['recorded','shared','independent']
SPLITS=['event','component','purged']


def design():
    return pd.read_csv(DESIGN/'physical.csv').query('task in @TAGS').to_dict('records')


def center(x):
    z=x.astype(float)
    return (z-z[:,:51].mean(1,keepdims=True)).astype(np.float32)


def create():
    assert digest(list((DESIGN/'physical').glob('*.npz'))+[DESIGN/'physical.csv'])==pd.read_csv(ROOT/'results/S534/seal.csv').iloc[0].to_dict()
    assert digest(list((SOURCE/'calls').glob('*.npz')))==pd.read_csv(ROOT/'results/S530/seal.csv').iloc[0].to_dict()
    lookup=pd.read_csv(DATA/'panel.csv')
    table={}
    for r in runs(BASE):
        if r.tag not in TAGS:continue
        src=f'{r.tag}-{r.person:02d}-{r.run:02d}.npz'
        i=r.channels.index('Pz')
        t,_=segment(r.codes,r.trial,r.rep)
        z=t.ravel()[:,None]+np.arange(-51,154)
        assert z.min()>=0 and z.max()<len(r.X)
        assert np.min(t[1:,0]-t[:-1,-1])>=205
        pz=r.X[:,i]
        rng=np.random.default_rng([535,TAGS.index(r.tag),r.person,r.run])
        white=rng.standard_normal(len(pz))
        recorded=center(pz[z]);shared=center(white[z]);independent=center(rng.standard_normal(z.shape))
        X=r.X[:,[r.channels.index(name)for name in SITES]]
        b=eeg_view(X,dict(tick=t.ravel(),rate=r.fs))
        assert b['supported'].all()
        for h in range(len(t)):
            use=slice(h*t.shape[1],(h+1)*t.shape[1])
            table[src,h]=dict(recorded=recorded[use],shared=shared[use],independent=independent[use],
                            eeg=b['x'][use],label=r.target[t[h]],time=t[h])
    for row in design():
        i=row['index'];f=f'{i:03d}.npz'
        p=row['person'];g=row['task']
        with np.load(DESIGN/'physical'/f)as z:rank=z['rank'];t=z['t'];y=z['y']
        a=lookup[(lookup.tag==g)&(lookup.person==p)]
        images=[]
        for r in a.itertuples():
            D=table.pop((r.source,r.trial))
            with np.load(DATA/'signals'/r.file)as x,np.load(DATA/'keys'/r.file)as q:
                np.testing.assert_array_equal(x['recorded'],D['eeg'][q['permutation']])
            images.append(D)
        def get(name):return np.concatenate([u[name]for u in images])
        np.testing.assert_array_equal(get('time'),t.ravel())
        np.testing.assert_array_equal(get('label'),y.ravel())
        save(OUT/'waves'/f,**{v:get(v)[rank]for v in CASES})
        e=get('eeg')[:,4:,:].astype(float)
        X=(e-e.mean(2,keepdims=True)).reshape(len(e),-1)
        with np.load(SOURCE/'calls'/f)as z:part=z['part'];block=z['block']
        g=rank//t.shape[1]
        save(OUT/'learn'/f,x=X[rank],y=y.ravel()[rank],part=part,block=block)
        # The only permitted use of physical edges in fitting is purging.
        links=[]
        for k in (1,2,3):
            a=np.arange(y.size-k);a=a[a//t.shape[1]==(a+k)//t.shape[1]]
            links.append(np.stack([a,a+k],axis=1))
        u=np.argsort(rank)[np.concatenate(links)]
        assert np.all(g[u[:,0]]==g[u[:,1]])
        save(OUT/'purge'/f,links=u)
    assert len(table)==0


def blind(i):
    f=f'{i:03d}.npz'
    edges={}
    with np.load(OUT/'waves'/f)as z:
        for name in CASES:
            a=z[name]
            edges[name]=varying(a[:,:,None],compatible(a))
    save(OUT/'graph'/f,**edges)


def one_fold(y,train,held,links):
    """No test-test edges. All predictions are invariant to every held label."""
    i,j=links[:,:2].T
    u=train[i]&train[j];v=train[i]&held[j];w=train[j]&held[i]
    tr=np.cumsum(train)-1;te=np.cumsum(held)-1
    e=np.column_stack([tr[i[u]],tr[j[u]]])
    pairs=np.column_stack([tr[np.r_[i[v],j[w]]],te[np.r_[j[v],i[w]]]])
    target=y[train]
    a=~query_edges(target,e,pairs,int(held.sum()))[:,1:]
    # Training calibration with self-pairs structurally excluded.
    hit=np.zeros(len(target),bool)
    m,n=e.T
    hit[m[target[n]]]=True;hit[n[target[m]]]=True
    beta=log_odds(target,~hit)
    return a,beta


def split(part,links,mode):
    for f in np.unique(part):
        test=part==f
        train=~test
        if mode=='purged':
            i,j=links.T
            train[i[test[j]]]=False;train[j[test[i]]]=False
        yield f,test,train


def classify(i):
    f=f'{i:03d}.npz'
    with np.load(OUT/'learn'/f)as z:
        x=z['x'];y=z['y'];part=z['part'];block=z['block']
    with np.load(OUT/'purge'/f)as z:links=z['links']
    with np.load(OUT/'graph'/f)as z:graph={k:z[k]for k in CASES}
    n=len(y);result={}
    for mode in SPLITS:
        p=block if mode=='component'else part
        scores=np.full((n,1+3*len(CASES)),np.nan)
        fits=[];rows=[]
        for h,te,tr in split(p,links,mode):
            w,err=calibrate(x[tr],y[tr])
            fits.append(w)
            z=x[te]@w;scores[te,0]=z
            betas=[]
            for j,m in enumerate(CASES):
                a,beta=one_fold(y,tr,te,graph[m])
                betas.append(beta)
                scores[te,3*j+1:3*j+3]=a
                scores[te,3*j+3]=z+beta*a[:,0]
            rows.append((h,tr.sum(),te.sum(),err,*betas))
        assert np.isfinite(scores).all()
        result[mode]=scores;result[mode+'_fit']=np.stack(fits);result[mode+'_training']=np.array(rows)
    save(OUT/'scores'/f,**result)


def run():
    create()
    items=[r['index']for r in design()]
    with ProcessPoolExecutor(3)as pool:
        for method in (blind,classify):
            for j,row in enumerate(pool.map(method,items),1):
                if j%8==0:print(method.__name__,j,flush=True)
    tab(535,'inputs',[dict(group=v,**digest(list((OUT/v).glob('*.npz'))))for v in ('waves','learn','graph','purge')])
    q=digest(list((OUT/'scores').glob('*.npz')))
    tab(535,'seal',[q]);print(q)


if __name__=='__main__':run()
