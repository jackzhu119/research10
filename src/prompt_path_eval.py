"""S123. Independent algorithmic tests for scheduling and normalization."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from prompt_paths import CHOICES,resolve,infer
from path_decode import bank
from clock_code import infer as timing,PATHS
from contact_fast import native
from marginal_eval import blocks
from direct_blocks import StreamBlock
from repr_blocks import kim
from memory_boundary import law
from native_signal import DEFAULT
assert CHOICES==PATHS

def cases(base,stg,fer,ds,p):
    if ds!='Kim':yield from blocks(stg,fer,ds,p);return
    for b in kim(base,p):
        yield StreamBlock('Kim',p,b.visit,b.group,b.axis,b.task,'H',b.project(law(b)[0]),b.actual,DEFAULT)

def labels(b):
    tags=b.tags()
    if b.dataset=='Kim' and b.visit==1 and b.group==1:tags['dataset']='Kim_practice'
    return tags

def scores(b):
    tags=labels(b)
    a=b.active;w=a.dim*2
    offset=int(tags['dataset']=='Kim_practice')
    policy,state,survival,miss,closed=infer(a.command,a.run,w,offset)
    idx,_,supported,pred,_,_,_=bank(a,('carry',b.route,750))
    choice,tie,d,e,cert=timing(pred[:,:,1],a.n[idx],supported)
    end=survival[-1]
    point=state[-1]
    clock=resolve(tie[-1])
    summary=dict(**tags,paths=end.sum(),cc_conflicts=miss[:,0].sum(),cc_packets=closed[:,0].sum(),
        rr_conflicts=miss[:,3].sum(),rr_packets=closed[:,3].sum(),clock=PATHS[choice[-1]],certified=cert[-1],
        distance=d[-1],errors=e[-1],compatible=bool((end&tie[-1]).any()),
        all_compatible=bool(not (tie[-1]&~end).any()),known=bool(end.sum()==1))
    y=np.column_stack([b.actual[idx],a.n[idx]])
    correct=(pred==y[:,None,:]).all(-1)
    j=np.arange(len(idx))
    candidate=correct[j,policy[idx]]
    pref=correct[j,choice[:-1]]
    carry=correct[:,0];fit=correct[j,choice[-1]]
    per=[]
    for k in (0,1):
        r=k+2;ix=np.flatnonzero(a.run==r);keep=a.run[idx]==r
        count=lambda m:int(m[keep].sum())
        decisions=state[ix,k]
        first=np.flatnonzero(decisions>=0)
        dsc=dict(zip([-2,-1,0,1],['incompatible','ambiguous','C','R']))
        info=dict(**tags,run=r,choice=dsc[point[k]],clock=dsc[clock[k]],certified=bool(cert[-1]),
           prefix=dsc[decisions[-1]],first=first[0]+1 if len(first) else 0,events=keep.sum(),
           cc_conflicts=miss[ix,0].sum(),rr_conflicts=miss[ix,3].sum(),
           resolved=(decisions>=0).sum(),compelled=(decisions==1).sum(),
           carry=count(carry),prompt=count(candidate),timing=count(pref),complete=count(fit),
           fixes=count(candidate&~carry),losses=count(~candidate&carry),
           clock_fixes=count(pref&~carry),clock_losses=count(~pref&carry),
           rescued=count(~pref&candidate),lost=count(pref&~candidate))
        per.append(info)
    return summary,per

def unit(job):return [scores(b) for b in cases(*job)]
def summarize(a,b,dest):
    keys=['dataset','axis']
    dest.mkdir(exist_ok=True,parents=True)
    t=a.groupby(keys).agg(blocks=('paths','size'),none=('paths',lambda x:(x==0).sum()),
        unique=('known','sum'),matches=('compatible','sum'),cc_conflicts=('cc_conflicts','sum'),
        rr_conflicts=('rr_conflicts','sum'),cc_packets=('cc_packets','sum'),rr_packets=('rr_packets','sum'))
    print(t.to_string())
    t.to_csv(dest/'alignment.csv')
    c=b.groupby(keys+['run','certified','choice','clock']).agg(edges=('person','size'),people=('person','nunique'))
    c.to_csv(dest/'consistency.csv')
    print(b[b.certified].groupby(['dataset','choice','clock']).size().unstack(fill_value=0).to_string())
    fields=['events','resolved','compelled','cc_conflicts','rr_conflicts','carry','prompt','timing','complete',
      'fixes','losses','clock_fixes','clock_losses','rescued','lost']
    u=b.groupby(keys+['run'])[fields].sum()
    assert (u.prompt==u.carry+u.fixes-u.losses).all()
    assert (u.prompt==u.timing+u.rescued-u.lost).all()
    u.to_csv(dest/'joint.csv')
    print(b.groupby('dataset')[fields].sum().to_string())
    b.groupby(keys+['run','prefix','first']).size().rename('count').to_csv(dest/'prefix.csv')
    a.groupby(keys+['paths','clock','certified','compatible']).size().rename('count').to_csv(dest/'path.csv')
def run(base,stg,fer,tmp,dest,workers):
    native()
    jobs=[(base,stg,fer,ds,p) for ds,n in [('Stieger',62),('Forenzo',25),('Kim',37)] for p in range(1,n+1)]
    with ProcessPoolExecutor(workers) as pool:
        u=[z for part in pool.map(unit,jobs) for z in part]
    assert len(u)==3588+475+280
    a=pd.DataFrame([x for x,_ in u])
    b=pd.DataFrame([y for _,rows in u for y in rows])
    tmp.mkdir(exist_ok=True,parents=True)
    a.to_csv(tmp/'phases.csv.gz',index=False);b.to_csv(tmp/'boundary.csv.gz',index=False)
    summarize(a,b,dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:6]),int(sys.argv[6]))
