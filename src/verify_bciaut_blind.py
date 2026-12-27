"""S551. Verify independent chronology, access risk and fold forecasts."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from bciaut_blind import JOBS,PHASES,OUT,VIEWS,name,check,graphs,reference
from verify_pooled_epochs import physical,match
from safe_epochs import audit
from pair_exclusion import overlap,replay,totals,purge
from overlap_exclusion import folds
from first_order import ROOT,tab


def basis(f):
    keys=[];clocks=[];groups=[]
    start=0;block=0
    for phase in PHASES:
        v=reference(f,phase)
        clocks.append(start+v['block']*100000+v['clock'])
        groups.append(block+v['block'])
        block=groups[-1].max()+1
        start=clocks[-1].max()+100000
        keys.append(v)
    return keys,np.concatenate(clocks),np.concatenate(groups)


def inside(edge,lo,hi):
    i,j=edge[:,:2].T
    z=edge[(i>=lo)&(i<hi)&(j>=lo)&(j<hi)].copy()
    z[:,:2]-=lo
    return z


def align(f,data,t,g,breakpoint):
    with np.load(VIEWS/f)as z:pz=np.concatenate([z[h+'_pz']for h in PHASES])
    real=physical(t,350);short=physical(t,300)
    for mode,r in data.items():
        e=r['edges']
        expected=set()
        if mode in ('whole','shared','prefix'):
            expected=set(map(tuple,short if mode=='prefix'else real))
        seen=set(map(tuple,e))
        assert len(seen)==len(e)
        missed=expected-seen
        constant=0
        if mode in ('whole','prefix'):
            w=300 if mode=='prefix'else 350
            for i,j,d in missed:
                if np.ptp(pz[i,d:w])==0 or np.ptp(pz[j,:w-d])==0:constant+=1
        a,b=e[:,:2].T
        yield dict(mode=mode,epochs=len(t),raw=r['raw'],truth=len(expected),found=len(e),
              missed=len(missed),flat=constant,extra=len(seen-expected),cross=(g[a]!=g[b]).sum(),
              between=((a<breakpoint)!=(b<breakpoint)).sum(),**match(g,t,r['group'],r['time']))


def simulate(y,g,t,part,e,seed):
    allparts=np.vstack([part,np.random.default_rng(seed).integers(5,size=(128,len(t)))])
    counts=np.zeros((len(allparts),2));pairs=np.zeros(len(allparts))
    keep=np.zeros(len(allparts));full=np.zeros(len(allparts));errors=0
    direct=~folds(y,e,part)[:,1:]
    for h in np.unique(g):
        ii=np.flatnonzero(g==h)
        a=overlap(t[ii],346);b=overlap(t[ii],349)
        group=allparts[:,ii]
        z=replay(y[ii],a,group)
        errors+=np.count_nonzero(z[0]!=direct[ii])
        win,n=totals(y[ii],group,z)
        counts+=win;pairs+=n
        keep+=purge(group,a,5);full+=purge(group,b,5)
    # Score within decisions only, including the actual observable graph.
    hits=np.zeros(2);denom=0
    for h in np.unique(g):
        ix=g==h
        nums,n=totals(y[ix],part[ix],direct[None,ix])
        hits+=nums[0];denom+=n[0]
    assert denom==pairs[0]
    s=counts[1:].sum(0)/pairs[1:].sum();m=counts[0]/pairs[0]
    obs=hits/denom
    return dict(repeats=128,held_pairs=denom,simulated_pairs=pairs[1:].sum(),different_bits=errors,
       realized_direct=obs[0],realized_chain=obs[1],first_direct=m[0],first_chain=m[1],
       sim_direct=s[0],sim_chain=s[1],sim_keep=keep[1:].mean()/(4*len(y)),
       sim_any_keep=full[1:].mean()/(4*len(y)))


def visit(job):
    p,v=job;f=name(p,v)
    keys,t,g=basis(f)
    data,c=graphs(f)
    gap=len(keys[0]['y'])
    meta=dict(person=p,visit=v,part='pilot'if p==1 else 'held')
    accuracy=[dict(**meta,**r)for r in align(f,data,t,g,gap)]
    stats=[];cost=[]
    true=physical(t,353)
    assert np.all(g[true[:,0]]==g[true[:,1]])
    e=data['whole']['edges']
    for h,phase in enumerate(PHASES):
        lo,hi=(0,gap)if h==0 else(gap,len(g))
        ix=slice(lo,hi)
        z=keys[h]
        with np.load(OUT/'splits'/f)as a:part=a[phase+'_event']
        E=inside(e,lo,hi)
        q=simulate(z['y'],z['block'],z['clock'],part,E,[551,p,v,h,5])
        stats.append(dict(**meta,phase=phase,**q))
        ref=inside(true,lo,hi)
        for mode,parts in [('event',part),('component',c[ix])]:
            for method,edges in [('available',E),('all_samples',ref)]:
                d=audit(parts,edges)
                cost.append(dict(**meta,phase=phase,mode=mode,graph=method,folds=len(np.unique(parts)),
                           min_fold=np.bincount(parts,minlength=5).min(),max_fold=np.bincount(parts,minlength=5).max(),**d))
    return accuracy,stats,cost


def run(pilot=False):
    if not pilot:check()
    jobs=JOBS[:7]if pilot else JOBS
    tables=[[],[],[]]
    with ProcessPoolExecutor(3)as pool:
        for i,row in enumerate(pool.map(visit,jobs),1):
            for a,b in zip(tables,row):a.extend(b)
            if i%21==0:print('verified',i,flush=True)
    a,s,c=[pd.DataFrame(q)for q in tables]
    acc=a.groupby(['part','mode']).agg(dict.fromkeys(['epochs','raw','truth','found','missed','flat','extra',
             'cross','between','groups','exact','ordered','timed','whole_partition','whole_time'],'sum')).reset_index()
    rep=s.groupby(['part','phase']).agg(people=('person','nunique'),visits=('visit','size'),pairs=('held_pairs','sum'),
         simulated_pairs=('simulated_pairs','sum'),disagreements=('different_bits','sum'),
         **{k:(k,'mean')for k in s if k.startswith(('first_','realized_','sim_'))}).reset_index()
    agg=c.groupby(['part','phase','mode','graph']).agg(dict.fromkeys(['windows','edges','crossing','exposed','planned','kept'],'sum')).reset_index()
    agg['retention']=agg.kept/agg.planned
    print(acc[['part','mode','missed','flat','extra','between','groups','timed']].to_string(index=False))
    print(rep.round(6).to_string(index=False))
    if not pilot:
        for kind,d in [('verification',a),('replication',s),('purge',c)]:
            d.to_csv(OUT/(kind+'.csv'),index=False)
        pre=pd.read_csv(ROOT/'results/S551/forecast.csv')
        m=pre.query("arm=='whole' and match=='observable'") # avoid shadowing scalar names below
        report=rep.merge(m[['part','phase','direct','chain','retention']],on=['part','phase'],validate='one_to_one')
        for key in ['direct','chain','keep']:
            report['error_'+key]=report['sim_'+key]-report['retention'if key=='keep'else key]
        tab(551,'predictive',report)
        tab(551,'recovery',acc)
        tab(551,'protection',agg)


if __name__=='__main__':run('pilot'in sys.argv)
