"""Repeated scripts, all realizable object labels and design interventions (S557)."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib,sys
from itertools import product
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from simultaneous_design import fingerprint,OUT as INPUT
from simultaneous import opportunity,tie_integral

OUT=BASE/'s557out'


def risk(ix,y,g):
    """Unconditional single-exposure rate, given the actual support graph."""
    d,m,k=ix.shape
    t=ix[np.arange(d),y]
    choices=np.array(list(product(range(k),repeat=d)))
    rows=np.arange(len(choices));axes=np.arange(d)
    selected=t[axes,choices]
    # Count all incident positives, then remove the held positives.
    exposure=g[t.ravel()].sum(0)[None,:]-g[selected].sum(1)
    assert exposure.min()>=0
    hit=exposure>0
    pos=hit[rows[:,None],selected]
    neg=[];prob=np.ones(len(choices))
    for a in axes:
        other=ix[a,axes0(m,y[a])]
        cnt=hit[:,other].mean(axis=-1)
        low=cnt*(~pos[:,a,None])
        eq=np.where(pos[:,a,None],cnt,1.-cnt)
        prob*=tie_integral(low,eq)
        neg.append(cnt.mean())
    return prob.mean(),pos.mean(),np.mean(neg)


def axes0(m,a):
    return np.arange(m)!=a


def randomized(ix,g,rng,count):
    d,m,k=ix.shape
    target=np.zeros(d,dtype=int)
    a=np.arange(ix.size).reshape(k,d*m)
    # S550a creates new balanced draws even for a non-permutation source run.
    out=np.zeros((count,2,3))
    for j in range(count):
        cyc=np.take_along_axis(a,rng.random(a.shape).argsort(axis=1),axis=1).T.reshape(d,m,k)
        total=rng.permutation(ix.size).reshape(d,m,k)
        out[j,0]=risk(cyc,target,g)
        out[j,1]=risk(total,target,g)
    return out


def one(job):
    n,code,index,ix,g,count=job
    rng=np.random.default_rng([557,n,index])
    d,m,k=ix.shape
    cells=np.array(list(product(range(m),repeat=d)))
    answers=np.stack([risk(ix,y,g)for y in cells])
    assert abs(opportunity(ix,cells[0],1,g)-answers[0,0])<1.e-12
    # Multiple independent randomizations for each small set of repeated
    # layouts. BCIAUT uses one draw per physical block.
    model=randomized(ix,g,rng,count)
    return code,(answers,model)


def read(n):
    assert fingerprint(n)==pd.read_csv(ROOT/f'results/S{n}/seal.csv').iloc[0].to_dict()
    a=pd.read_csv(INPUT[n]/'expected.csv')
    # Compare the measured graph with the sealed measured-graph credit.
    # The separate non-Pz opportunity need not be identical on flat Pz spans.
    outcome=pd.read_csv(INPUT[n]/'decisions.csv.gz',usecols=['file','block','held','direct'])
    a=a.merge(outcome,on=['file','block','held'],validate='one_to_one')
    q=a[(a.part=='held')&(a.held==1)]
    records=[];layout={}
    for f,d in q.groupby('file'):
        with np.load(INPUT[n]/'inputs'/f'{f:03d}.npz')as z:
            ix=z['ix'];y=z['target'];g=z['whole']
        for r in d.itertuples():
            i=r.block
            pos=ix[i].astype('<i4')
            key=(pos.shape,pos.tobytes(),np.packbits(g[i]).tobytes())
            code=hashlib.sha256(str(key[0]).encode()+key[1]+key[2]).hexdigest()
            if code not in layout:
                layout[code]=(pos,g[i],np.zeros(1,dtype=int))
            rep=int(layout[code][2][0])
            layout[code][2][0]+=1
            obj=int(np.ravel_multi_index(y[i],(ix.shape[2],)*ix.shape[1]))
            records.append(dict(study=r.study,person=r.person,visit=r.visit,block=i,file=f,layout=code,object=obj,
                       rep=rep,forecast=r.forecast,measured=r.direct))
    return records,layout


def run(n):
    records,layout=read(n)
    jobs=[(n,code,i,x,g,4096 if n==556 else int(count[0]))for i,(code,(x,g,count))in enumerate(layout.items())]
    with ProcessPoolExecutor(3)as pool:fits=dict(pool.map(one,jobs,chunksize=8 if n==555 else 1))
    OUT.mkdir(exist_ok=True)
    original=[];rows=[];rngs=[]
    for r in records:
        code=r['layout']
        a,m=fits[code]
        obs=a[r['object']]
        assert abs(obs[0]-r['measured'])<1.e-12
        d=m[r['rep']] if n==555 else m.mean(0)
        pos=layout[code][0]
        original.append({**r,'regular':int(np.all(pos//(pos.shape[0]*pos.shape[1])==np.arange(pos.shape[2]))),'cells':len(a),'alternative_min':a[:,0].min(),'alternative_max':a[:,0].max()})
        for tag,values in [('actual',obs),('all_choices',a.mean(0)),('random_per_rotation',d[0]),
                             ('unrestricted_shuffle',d[1])]:
            rows.append(dict(**r,design=tag,rate=values[0],contact_pos=values[1],contact_neg=values[2],
                    exposure_gap=values[2]-values[1],chance=1/len(a)))
    for code,(a,m)in fits.items():
        rngs.append(dict(layout=code,answers=len(a),randomized=len(m),uniform=a[:,0].mean(),minimum=a[:,0].min(),
                  maximum=a[:,0].max(),cyclic=m[:,0,0].mean(),unrestricted=m[:,1,0].mean(),chance=1/len(a)))
    base=pd.DataFrame(original)
    b=pd.DataFrame(rows);models=pd.DataFrame(rngs)
    for key,z in [('prompts',base),('changes',b),('layouts',models)]:
        z.to_csv(OUT/(key+str(n)+'.csv.gz'),index=False)
    entries=[]
    for task,d in base.groupby('study'):
        q=models[models.layout.isin(d.layout)]
        def script(x):
            return tuple(zip(x.layout,x.object))
        scripts=[script(g)for _,g in d.groupby('file')]
        entries.append(dict(study=task,files=len(scripts),scripts=len(set(scripts)),blocks=len(d),distinct_layouts=len(q),irregular=len(d)-d.regular.sum(),
           observed_assignments=len(d.drop_duplicates(['layout','object'])),assignments=q.answers.sum(),random_draws=q.randomized.sum(),
           min_uniform=q.uniform.min(),max_uniform=q.uniform.max(),chance=q.chance.mean(),
           better_than_chance=(q.uniform>q.chance).sum(),alternative_min=q.minimum.min(),alternative_max=q.maximum.max()))
    summary=b.groupby(['study','design']).agg(rows=('block','size'),rate=('rate','mean'),chance=('chance','mean'),
            pos=('contact_pos','mean'),neg=('contact_neg','mean'),gap=('exposure_gap','mean')).reset_index()
    tag='bciaut'if n==555 else'bnci'
    tab(557,tag+'_counts',entries);tab(557,tag,summary)
    print(pd.DataFrame(entries)[['study','scripts','blocks','distinct_layouts','observed_assignments','assignments','better_than_chance']].to_string(index=False))
    print(summary.round(6).to_string(index=False))


if __name__=='__main__':run(int(sys.argv[1]))
