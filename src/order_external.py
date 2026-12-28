"""S571/S572. Exact minimum-lag covers without within- or between-packet labels."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from typing_packets import digest
from rotation_decomposition import save
from matrix_views import CB,OB,available,name,load
from openbmi_native import NATIVE
from erp_script import OUT,MODES,JOBS,signature
from certified_order import certificate
from path_certificate import bound
from waveform_overlap import partition

CROOT=BASE/'s569out'/'graphs'
RESULT=BASE/'s572external'


def list_inputs(which):
    if which==CB:
        files=[CROOT/name(CB,p,v,c)for p,v,c in available(CB)if p!=1]
        d=pd.read_csv(ROOT/'results/S569/seal.csv').set_index('key')
        assert digest(files)==d.loc['graphs'].to_dict()
        return [(f,'held',[('recorded',240),('independent',240)],100,10)for f in files]
    assert which==OB
    d=pd.read_csv(ROOT/'results/S570/seal.csv').set_index('kind')
    for row in signature():
        t=row.pop('kind')
        assert row==d.loc[t].to_dict()
    return [(OUT/'graphs'/name(OB,p,v,'test'),'held'if p>2 else 'pilot'+str(p),
         [(m,800)for m in MODES],36,60)for p,v in JOBS]


def solve(e,n,r,w,u,seed):
    # Apply a fresh permutation even to a graph already reconstructed blind.
    # old[i] is the row in the published arrays corresponding to new row i.
    old=np.random.default_rng(seed).permutation(n)
    new=np.argsort(old)
    src=e.copy()
    src[:,:2]=new[src[:,:2]]
    g,t=partition(n,src)
    res=dict(all_links=dict(status='raw',cost=-1,group=g,time=t))
    res['global']=certificate(n,src,r,w,u)
    res['distinct']=bound(n,src,r,w,u)
    for v in res.values():
        for k in ('group','time'):v[k]=v[k][new]
    return res


def derive(which):
    results=[]
    for it,(f,split,modes,r,w)in enumerate(list_inputs(which)):
        data={}
        with np.load(f)as a:
            for mode,u in modes:
                e=a[mode+'_edges']
                assert e.dtype.kind in 'iu'
                for met,z in solve(e,r*w,r,w,u,[572,it]).items():
                    data.update({mode+'_'+met+'_'+k:v for k,v in z.items()})
        out=RESULT/which/f.name
        save(out,**data)
        results.append(out)
    tab(572,which+'_seal',[digest(results)])
    print('blind clock certificates',which,len(results),flush=True)


def physical(t,u):
    links=[]
    rows=np.argsort(t)
    assert (np.diff(t[rows])>0).all()
    for a,i in enumerate(rows):
        for j in rows[a+1:]:
            gap=int(t[j]-t[i])
            if gap>u-4:break
            links.append((int(i),int(j),gap))
    return set(links)


def compare(t,r,w,g,rel):
    """Physical grouping is used only by this scorer, not by solve."""
    v=g.reshape(r,w)
    good=(v.min(1)>=0)&(np.ptp(v,axis=1)==0)
    if np.any(good):
        sizes=np.bincount(g[g>=0])
        good[good]=sizes[v[good,0]]==w
    exact=rel.reshape(r,w)
    obs=t.reshape(r,w)
    rank=obs.argsort(1).argsort(1)
    valid=good&(exact.min(1)>=0)
    ordered=(exact.argsort(1).argsort(1)==rank).all(1)&valid
    matched=((obs-obs.min(1)[:,None])==exact).all(1)&ordered
    return dict(components=int(len(np.unique(g[g>=0]))),groups=int(good.sum()),
        ordered=int(ordered.sum()),relative=int(matched.sum()),whole=int(matched.all()))


def verify(which):
    entries=list_inputs(which)
    a=pd.read_csv(ROOT/f'results/S572/{which}_seal.csv').iloc[0]
    assert digest([RESULT/which/f.name for f,*_ in entries])==a.to_dict()
    rr=[];hist=[]
    for f,split,modes,r,w in entries:
        t=load('onset',f.name)['t'].astype(int)
        if which==OB:
            with np.load(NATIVE/'mapping'/f.name)as z:
                np.testing.assert_array_equal(t,z['t'][z['source']])
                t=z['t'].astype(int)
        with np.load(f)as graph,np.load(RESULT/which/f.name)as sol:
            for mode,u in modes:
                expected=physical(t,u)if mode in ('recorded','native','shared')else set()
                found=set(map(tuple,graph[mode+'_edges'].tolist()))
                assert len(found)==len(graph[mode+'_edges'])
                extra=found-expected
                rec=dict(cohort=which,split=split,mode=mode,recordings=1,packets=r,events=r*w,
                         expected=len(expected),found=len(found),missed=len(expected-found),
                         extra=len(extra),extra_cross=sum(i//w!=j//w for i,j,s in extra))
                for met in ['all_links','global','distinct']:
                    prefix=mode+'_'+met+'_'
                    status=sol[prefix+'status'].item()
                    z=compare(t,r,w,sol[prefix+'group'],sol[prefix+'time'])
                    rr.append(dict(**rec,method=met,status=status,certified=int(status=='certified'),**z))
                hist.extend((split,mode,u-s)for _,_,s in extra)
    tb=pd.DataFrame(rr)
    fields=['cohort','split','mode','method']
    result=tb.groupby(fields,as_index=False).sum(numeric_only=True)
    tab(572,which+'_validation',result)
    tab(571,which+'_abstain',tb.groupby(fields+['status'],as_index=False).size())
    if hist:
        frame=pd.DataFrame(hist,columns=['split','mode','support'])
        tab(572,which+'_incidental',frame.groupby(['split','mode','support'],as_index=False).size())
    print(result[(result.split=='held')&result['mode'].isin(['native','recorded'])].to_string(index=False))


if __name__=='__main__':
    (derive if sys.argv[1]=='derive'else verify)(sys.argv[2])
