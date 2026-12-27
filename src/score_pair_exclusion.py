"""Physical opportunity before consulting the S530 graph and folds."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import sys
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from appliance_eeg import collect
from pool_quota import DATA,OUT as SOURCE
from typing_packets import digest
from overlap_exclusion import folds
from pair_exclusion import forecast,overlap,purge,replay,totals
from rotation_decomposition import save

OUT=BASE/'s534out'


def records():
    d=pd.read_csv(SOURCE/'panel.csv')
    keys=pd.read_csv(DATA/'panel.csv')
    for tag,x in d.groupby('tag'):
        lee=tag in ('DL','EL','TV','BS')
        if lee:u=collect(tag,['person','lag','order','digits','cue'],'s379features')
        for r in x.itertuples():
            if lee:
                ix=u.person==r.person
                rank=u.order[ix]
                ticks=np.sort(u.lag[ix],axis=1)
                a=np.argsort(rank,axis=1)
                np.testing.assert_array_equal(a,np.argsort(u.lag[ix],axis=1))
                y=np.take_along_axis(u.digits[ix],a,axis=1)==u.cue[ix,None]
                raw_span=399
                match_span=396
            else:
                book=keys[(keys.tag==tag)&(keys.person==r.person)]
                rank=[];ticks=[];y=[]
                for p in book.file:
                    with np.load(DATA/'keys'/p)as q:
                        rank.append(q['permutation'])
                        y.append(q['mask'][:,q['cue'].item()])
                        ticks.append(q['tick'])
                rank=np.stack(rank);y=np.stack(y);ticks=np.stack(ticks)
                # 16 mean bins at 256 Hz. S530 alignment requires >=8
                # matched bins. The physical acquisition window is wider.
                grid=np.ceil(np.arange(-4,13)*256/20).astype(int)
                assert np.all(np.diff(ticks,axis=1)==64)
                valid=[int(grid[h]-grid[0])for h in range(1,9)if np.ptp(grid[h:]-grid[:-h])==0]
                assert valid==[64]
                match_span=64
                raw_span=int(grid[-1]-grid[0]-1)
            assert len(ticks)==r.units and (y.sum(1)==r.k).all()
            rng=np.random.default_rng([530,r.index,0])
            index=rng.permutation(y.size)
            chronological=(rank+r.n*np.arange(r.units)[:,None]).ravel()[index]
            yield r,chronological,y,ticks,match_span,raw_span


@lru_cache(10000)
def one(n,lab,steps,span,raw):
    y=np.frombuffer(lab,dtype=bool)
    t=np.r_[0,np.frombuffer(steps,dtype='<i4').cumsum()]
    assert n==len(y)==len(t)
    a=forecast(y,overlap(t,span))
    b=forecast(y,overlap(t,raw))
    return dict(**a,raw_keep=b['keep'],raw_edges=b['edges'],raw_direct=b['direct'],raw_chain=b['chain'])


def derive():
    summary=[]
    for r,rank,y,t,m,raw in records():
        file=f'{r.index:03d}.npz'
        d=[one(len(v),v.tobytes(),np.diff(w).astype('<i4').tobytes(),m,raw) for v,w in zip(y,t)]
        df=pd.DataFrame(d)
        save(OUT/'physical'/file,rank=rank,y=y,t=t,m=np.array(m),raw=np.array(raw))
        summary.append(dict(task=r.tag,person=r.person,index=r.index,m=m,raw=raw,events=y.size,units=len(y),
             **df[['direct','chain','keep','raw_direct','raw_chain','raw_keep']].mean().to_dict(),
             **df[['edges','raw_edges','pairs']].sum().to_dict()))
    a=pd.DataFrame(summary)
    a.to_csv(OUT/'physical.csv',index=False)
    tab(534,'forecast',a.groupby('task').agg(people=('person','size'),events=('events','sum'),units=('units','sum'),
          measured_span=('m','min'),physical_span=('raw','min'),eligible_edges=('edges','sum'),raw_edges=('raw_edges','sum'),
          direct=('direct','mean'),chain=('chain','mean'),eligible_keep=('keep','mean'),
          raw_direct=('raw_direct','mean'),raw_chain=('raw_chain','mean'),physical_keep=('raw_keep','mean')).reset_index())
    z=digest(list((OUT/'physical').glob('*.npz'))+[OUT/'physical.csv'])
    tab(534,'seal',[z]);print(z)


def observed(job):
    i,task,person=job
    f=f'{i:03d}.npz'
    with np.load(OUT/'physical'/f)as z:
        y=z['y'];t=z['t'];rank=z['rank'];m=int(z['m']);raw=int(z['raw'])
    n=y.shape[1];order=np.argsort(rank)
    np.testing.assert_array_equal(rank[order],np.arange(y.size))
    with np.load(SOURCE/'graphs'/f)as z:
        e=z['e']
        u,v=rank[e[:,:2]].T
        assert np.all(u//n==v//n)and np.all(u<v)
    with np.load(SOURCE/'roles'/f)as z:
        flat=z['y']
        np.testing.assert_array_equal(flat[order],y.ravel())
    with np.load(SOURCE/'calls'/f)as z:
        rng=np.random.default_rng([534,i])
        parts=np.vstack([z['part'],rng.integers(5,size=(128,y.size))])[:,order].reshape(129,len(t),n)
        control=z['block'][order].reshape(-1,n)
        assert np.all(control==control[:,:1])
        primary=~folds(flat,e,z['part'])[order,1:].reshape(-1,n,2)
        assert not folds(flat,e,z['block']).any()
    support=np.zeros((len(y),n,n),bool)
    support[u//n,u%n,v%n]=True;support[v//n,v%n,u%n]=True
    assert support.sum()==2*len(e)
    fields=['direct','chain','pairs','eligible_keep','physical_keep','cross_fold','raw_cross_fold']
    tall=np.zeros((129,len(fields)))
    for j,(z,r,p,mat)in enumerate(zip(y,t,parts.transpose(1,0,2),support)):
        a=overlap(r,m);full=overlap(r,raw)
        np.testing.assert_array_equal(a,mat)
        replayed=replay(z,mat,p)
        np.testing.assert_array_equal(replayed[0],primary[j])
        scores,count=totals(z,p,replayed)
        def split_edges(g):
            v,w=np.nonzero(np.triu(g,1))
            return np.sum(p[:,v]!=p[:,w],1)
        tall+=np.column_stack((scores,count,purge(p,a,5),purge(p,full,5),split_edges(a),split_edges(full)))
        # Verify retained training slots against literal removal on the reference fold.
        for graph in (a,full):
            cost=0
            for h in range(5):
                test=p[0]==h;train=(~test)&~(graph@test)
                assert not graph[train][:,test].any()
                cost+=int(train.sum())
            assert purge(p[:1],graph,5)[0]==cost
    save(OUT/'split'/f,parts=parts,reference=primary,totals=tall,fields=np.array(fields))
    result=[]
    for label,vals in [('original',tall[0]),('repeats',tall[1:].sum(0))]:
        r=dict(zip(fields,vals))
        slots=4*y.size*(1 if label=='original'else 128)
        for k in ('direct','chain'):r[k]/=r['pairs']
        for k in ('eligible_keep','physical_keep'):r[k]/=slots
        result.append(dict(task=task,person=person,index=i,setting=label,commands=len(y),events=y.size,
                           valid_slots=slots,held_component_keep=1.,held_component_cross=0,**r))
    return result


def score():
    assert digest(list((SOURCE/'calls').glob('*.npz')))==pd.read_csv(ROOT/'results/S530/seal.csv').iloc[0].to_dict()
    for h in pd.read_csv(ROOT/'results/S530/inputs.csv').to_dict('records'):
        ref=SOURCE/h.pop('view')
        assert digest(list(ref.glob('*.npz')))==h
    seal=digest(list((OUT/'physical').glob('*.npz'))+[OUT/'physical.csv'])
    assert pd.read_csv(ROOT/'results/S534/seal.csv').iloc[0].to_dict()==seal
    d=pd.read_csv(OUT/'physical.csv')
    jobs=[(r.index,r.task,r.person)for r in d.itertuples()]
    with ProcessPoolExecutor(3)as pool:
        rows=[]
        for i,result in enumerate(pool.map(observed,jobs),1):
            if i%20==0:print('replicated',i,flush=True)
            rows.extend(result)
    data=pd.DataFrame(rows)
    data.to_csv(OUT/'checks.csv',index=False)
    ans=[]
    for (c,label),g in data.groupby(['task','setting']):
        group=d[d.task==c].set_index('index')
        z=dict(task=c,setting=label,people=len(g),events=g.events.sum(),commands=g.commands.sum(),
               held_pairs=g.pairs.sum(),cross=g.cross_fold.sum(),raw_cross=g.raw_cross_fold.sum(),purged_cross=0,
               component_cross=0,component_kept=1.,component_auc=.5)
        for s,t in [('direct','direct'),('chain','chain'),('eligible_keep','keep'),('physical_keep','raw_keep')]:
            v=g.set_index('index')[s]
            y=group[t]
            z[s]=v.mean();z[s+'_error']=(v-y).mean()
        ans.append(z)
    tab(534,'validation',ans)
    print(pd.DataFrame(ans).loc[lambda x:x.setting=='repeats',['task','direct','direct_error','chain','chain_error','physical_keep','physical_keep_error']].round(5).to_string(index=False))


if __name__=='__main__':dict(derive=derive,score=score)[sys.argv[1]]()
