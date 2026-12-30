"""S649: prospective allocation check on recorded inventories only.
This script never imports scores as features or alters any time series.
"""
from collections import Counter
import itertools,sys
from math import log2
import numpy as np,pandas as pd
from counter_schedule import plan,evaluate
from support_check import records,TAGS
from first_order import BASE,ROOT,tab
from rotation_decomposition import save
from typing_packets import digest

DEST=BASE/'s649schedule'
MULTI=('won','Lee','cb','comb','rc')


def layouts():
    for g in TAGS:
        x=records(g)
        persons=x['person'];phase=x['phase'];position=x['position']
        valid=None;blocks=[]
        for r,q in enumerate(np.unique(phase)):
            ix=phase==q
            ids=np.unique(persons[ix])
            pos=np.unique(position[ix])
            table=np.full((len(ids),len(pos)),-1,int)
            table[np.searchsorted(ids,persons[ix]),np.searchsorted(pos,position[ix])]=x['target'][ix]
            assert (table>=0).sum()==ix.sum()
            use=(table>=0).all(1)
            if g not in ('DL','EL'):assert use.all()
            if valid is not None:np.testing.assert_array_equal(valid,ids[use])
            valid=ids[use];b=table[use]
            blocks.append(b)
            yield g,r,'item',b,int(len(ids)-use.sum()),int(ix.sum()-b.size)
        if g in MULTI:
            yield g,-1,'run',np.stack(blocks,1),0,0


def where(g,r,unit):
    return DEST/f'{g}_{unit}_{r+1}.npz'


def build():
    DEST.mkdir(exist_ok=True)
    seal=[]
    for g,r,unit,x,skip,gap in layouts():
        # One independent stream per phase. No response scores to compare.
        seed=[649,TAGS.index(g),r+1]
        y=plan(x,seed)
        path=where(g,r,unit)
        save(path,items=x,planned=y)
        seal.append(dict(panel=g,phase=r+1,unit=unit,people=len(x),slots=x.shape[1],
             width=1 if x.ndim==2 else x.shape[2],incomplete=skip,excluded_commands=gap,**digest([path])))
    tab(649,'seal',seal)
    print('sealed',len(seal),flush=True)


def reference(x):
    """Independent enumeration of the joint histogram and pair matches."""
    a=np.asarray(x).reshape(*x.shape[:2],-1)
    n,m=a.shape[:2];count=Counter(map(tuple,a.reshape(-1,a.shape[-1])))
    mi=0.;agree=0;hits=0
    for j in range(m):
        d=Counter(map(tuple,a[:,j]))
        hits+=max(d.values())
        for symbol,val in d.items():mi+=val/(n*m)*log2(val*m/count[symbol])
        agree+=sum(u==v for u,v in itertools.combinations(map(tuple,a[:,j]),2))
    return mi,1.-2*agree/(n*(n-1)*m),hits/(n*m)


def small():
    rows=[]
    for n,L,k in [(2,4,2),(3,3,3),(4,2,3),(3,4,2)]:
        # List every schedule and partition by per-person item multiplicities.
        a=np.array(list(itertools.product(range(k),repeat=n*L)),int).reshape(-1,n,L)
        z=(a[:,:,:,None]==np.arange(k)).sum(1)
        v=z.sum(1)
        cost=lambda u: np.where(u>0,u*np.log2(np.maximum(1,u)),0)
        m=(cost(z).sum((1,2))-cost(v).sum(1))/(n*L)+log2(L)
        c=(z*(z-1)).sum((1,2))
        _,start,g=np.unique(np.sort(a,axis=2).reshape(len(a),-1),axis=0,
                            return_index=True,return_inverse=True)
        g=g.ravel()
        best=np.full(len(start),np.inf);pairs=np.full(len(start),np.inf)
        np.minimum.at(best,g,m);np.minimum.at(pairs,g,c)
        avg=np.bincount(g,weights=m)/np.bincount(g)
        expected=1.-np.bincount(g,weights=c)/np.bincount(g)/(n*(n-1)*L)
        err=[]
        for j,s in enumerate(start):
            x=a[s];w=plan(x,[649,17,j])
            r=evaluate(x,w)
            assert r['balanced']['collisions']==pairs[j]
            err.append(max(abs(best[j]-r['balanced']['information']),
                           abs(avg[j]-r['reference']['independent_information']),
                           abs(expected[j]-r['reference']['independent_support'])))
        assert max(err)<1.e-11
        rows.append(dict(people=n,slots=L,options=k,schedules=len(a),inventories=len(start),
              certified=len(err),max_error=max(err)))
    tab(649,'small',rows)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


def score():
    u=pd.read_csv(ROOT/'results/S649/seal.csv').to_dict('records')
    results=[];characters=[]
    for g,r,unit,x,skip,gap in layouts():
        seal,=[q for q in u if q['panel']==g and q['phase']==r+1 and q['unit']==unit]
        f=where(g,r,unit)
        assert {h:seal[h]for h in ('files','size','sha256')}==digest([f])
        with np.load(f)as z:
            np.testing.assert_array_equal(z['items'],x)
            y=z['planned']
        d=evaluate(x,y)
        a=d['original'];b=d['balanced'];t=d['reference']
        def check(values,obs):
            np.testing.assert_allclose(reference(values),[obs[k]for k in ['information','support','oracle']],
                                       atol=1.e-11,rtol=0)
        check(x,a);check(y,b)
        base=dict(panel=g,phase=r+1,unit=unit,n=len(x),slots=d['slots'],width=d['width'],
                  incomplete=skip,excluded_commands=gap)
        results.append(dict(**base,before_bits=a['information'],after_bits=b['information'],
             before_support=a['support'],after_support=b['support'],prior=a['prior'],
             before_lookup=a['oracle'],after_lookup=b['oracle'],before_range=a['max_range'],
             after_range=b['max_range'],**t))
        if unit=='run':
            old=d['character_before'];new=d['character_after']
            check(x.reshape(len(x),-1),old);check(y.reshape(len(y),-1),new)
            characters.append(dict(**base,before=old['information'],after=new['information'],
                 unavoidable=d['within_index_lower'],
                 before_support=old['support'],after_support=new['support'],prior=old['prior'],
                 before_lookup=old['oracle'],after_lookup=new['oracle']))
    assert len(results)==len(u)
    tab(649,'allocation',results);tab(649,'characters',characters)
    f=pd.DataFrame(results)
    p=f[f.unit=='item'].groupby('panel',as_index=False).mean(numeric_only=True)
    p['total']=p.panel.map((f.n*f.slots)[f.unit=='item'].groupby(f.panel).sum())
    tab(649,'items',p.drop(columns=['phase','min_collisions']))
    print(p[['panel','n','total','before_bits','independent_information','after_bits','prior','before_lookup','after_lookup']].round(5).to_string(index=False))
    print(pd.DataFrame(characters)[['panel','before','after','unavoidable','before_lookup','after_lookup']].round(5).to_string(index=False))


if __name__=='__main__':
    {'build':build,'small':small,'score':score}[sys.argv[1]]()
