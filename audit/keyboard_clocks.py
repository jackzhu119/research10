"""S626. Timings are used to manufacture a positive control, then hidden.
Neither clock reconstruction nor graph-based splitting has access to times.
"""
from concurrent.futures import ProcessPoolExecutor
import sys,numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from keyboard_windows import PILOT,GUARD,join,save
from keyboard_predict import people,read
from order_external import solve,compare,physical
from erp_script import reconstruct
from typing_packets import digest
from certified_order import fast_compatible
from waveform_overlap import compatible

GRAPH=BASE/'s626graph'
MODES=['native','shared','independent']


def files(s):
    return [(s,i,v)for i in people(s)for v in([1]if s=='eye'else range(8,12))]


def derive(task):
    s,i,v=task;k=join(s,i,v)
    r,w=((30,18)if s=='eye'else (7,180))
    dest=GRAPH/k
    if dest.exists():return k
    x=read(GUARD/'native'/k)['wave'].astype(float)
    # Tick read for shared noise only, never passed to the solver.
    ticks=read(GUARD/'timing'/k)['tick'].ravel()
    n,u=x.shape
    assert n==r*w and len(ticks)==n
    rng=np.random.default_rng([626,int(s=='won'),i,v])
    white=rng.normal(size=ticks.max()+u)[ticks[:,None]+np.arange(u)]
    pure=rng.normal(size=x.shape)
    del ticks
    perm=rng.permutation(n);out=dict(permutation=perm,width=u)
    for mode,source in zip(MODES,[x,white,pure]):
        z=(source-source.mean(1,keepdims=True)).astype('f4')
        if i==PILOT[s]and v in [1,8]:
            test=z[:min(w,60)]
            assert set(map(tuple,fast_compatible(test)))==set(map(tuple,compatible(test)))
        q=reconstruct(z,perm,w)
        e=q['edges'];out[mode+'_edges']=e
        out[mode+'_dropped']=len(q['raw'])-len(e)
        for method,record in solve(e,n,r,w,u,[626,i,v]).items():
            out.update({mode+'_'+method+'_'+l:a for l,a in record.items()})
    save(dest,**out)
    return k


def signature(write=False):
    a=[join(*task)for s in PILOT for task in files(s)]
    r=[dict(view=g,**digest([d/k for k in a])) for g,d in
       [('signal',GUARD/'native'),('timing',GUARD/'timing'),('blind',GRAPH)]]
    if write:tab(626,'seal',r)
    else:assert r==pd.read_csv(ROOT/'results/S626/seal.csv').to_dict(orient='records')


def splits(t,width,links,g,seed):
    """Mimic five-fold random epoch assignment. Report exact sample intersections."""
    n=len(t)
    rng=np.random.default_rng(seed)
    row=rng.permutation(n)%5
    _,ids=np.unique(g,return_inverse=True)
    folds=rng.permutation(ids.max()+1)%5
    grouped=folds[ids]
    rr=[]
    all_links=list(links)
    expected=physical(t,width+3)  # every overlap of at least one sample
    for method,f in [('rows',row),('component',grouped)]:
        pairs=0;hit=set()
        intervals=[[]for _ in range(n)]
        for j,k,w in expected:
            if f[j]==f[k]:continue
            pairs+=1;hit.update((j,k))
            intervals[j].append((w,width));intervals[k].append((0,width-w))
        def covered(parts):
            end=total=0
            for a,b in sorted(parts):
                total+=max(b-max(end,a),0);end=max(end,b)
            return total
        extent=np.array(list(map(covered,intervals)))
        assert int((extent>0).sum())==len(hit)
        rr.append(dict(fold=method,n_folds=len(set(f)),rows=n,physical_pairs=len(expected),
                       crossing=pairs,leaked=len(hit),fully_shared=int((extent==width).sum()),
                       shared_samples=int(extent.sum()),sample_positions=n*width,
                       detected_crossing=sum(int(f[j]!=f[k])for j,k,w in all_links)))
    return rr


def verify():
    signature()
    records=[];safety=[]
    for s in PILOT:
        for task in files(s):
            _,i,v=task;k=join(*task)
            t=read(GUARD/'timing'/k)['tick']
            r,w=t.shape
            q=read(GRAPH/k)
            u=int(q['width'])
            group='pilot'if i==PILOT[s]else 'held'
            b=dict(study=s,group=group,files=1,commands=r)
            for mode in MODES:
                idx=mode+'_'
                prior=physical(t.ravel(),u)if mode!='independent'else set()
                found=set(map(tuple,q[idx+'edges'].tolist()))
                if mode=='native':
                    g=q[idx+'all_links_group']
                    assert g.min()>=0
                    for row in splits(t.ravel(),u,found,g,[626,i,v]):
                        safety.append(dict(**b,**row))
                for m in ('all_links','global','distinct'):
                    pre=idx+m+'_'
                    status=str(q[pre+'status'])
                    ok=compare(t.ravel(),r,w,q[pre+'group'],q[pre+'time'])
                    records.append(dict(**b,mode=mode,method=m,status=status,
                        expected=len(prior),found=len(found),missed=len(prior-found),
                        extra=len(found-prior),certified=int(status=='certified'),
                        dropped=int(q[idx+'dropped']),**ok))
    for tag,keys,frame in [
            ('clock',['study','group','mode','method'],records),
            ('status',['study','group','mode','method','status'],records),
            ('split',['study','group','fold'],safety)]:
        v=pd.DataFrame(frame).groupby(keys).sum(numeric_only=True).reset_index()
        tab(626,tag,v)
        if tag=='clock':print(v.loc[(v.group=='held')&(v.method=='distinct'),
                      ['study','mode','files','certified','whole','commands','relative','extra','missed']].to_string(index=False))
        if tag=='split':print(v.loc[v.group=='held',['study','fold','rows','leaked','fully_shared']].to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='seal':signature(True)
    elif sys.argv[1]=='score':verify()
    else:
        s=sys.argv[1];lo,hi=map(int,sys.argv[2].split('-'))
        tasks=[t for t in files(s)if lo<=t[1]<=hi]
        with ProcessPoolExecutor(max_workers=int(sys.argv[3]))as p:
            for key in p.map(derive,tasks):print('timing sealed',key,flush=True)
