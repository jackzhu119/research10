"""S510. Score sealed calls against previously separated time keys."""
from math import exp,lgamma
import numpy as np
import pandas as pd
from first_order import ROOT,tab
from typing_packets import KEY,CALL,digest
from appliance_eeg import idx,interval

METHODS=('native','scrambled','real','prior','old','mix','white','separate')


def evaluate(call,pi):
    n=len(pi)
    if n<2 or not np.array_equal(np.sort(pi),np.arange(n)):raise ValueError('index vector')
    if len(call)!=2*n+1:raise ValueError('expected first, path, adjacency')
    start=int(call[0])
    path=call[1:1+n]
    nxt=call[1+n:]
    true=np.argsort(pi)
    valid=start>=0
    route=path[0]>=0
    if valid:
        assert np.array_equal(np.sort(np.r_[start,nxt]),np.arange(n+1))
        final=int(np.flatnonzero(nxt==n)[0])
        exact_first=int(start==true[0])
        exact_last=int(final==true[-1])
        good=(nxt[true[:-1]]==true[1:]).sum()
    else:
        assert (call==-1).all()
        exact_first=exact_last=good=0
    if route:
        assert valid and start==path[0]and np.array_equal(np.sort(path),np.arange(n))
        assert np.array_equal(nxt[path],np.r_[path[1:],n])
    else:assert np.all(path==-1)
    correct=int(np.array_equal(path,true))
    assert correct==(good==n-1)
    return dict(valid=int(valid),route=int(route),complete=correct,first=exact_first,last=exact_last,
                transitions=int(good),adjacent=good/(n-1),expected_order=exp(-lgamma(n+1)),expected_edge=1/n)


def read():
    assert digest(list((CALL/'paths').glob('*.npz')))==pd.read_csv(ROOT/'results/S510/sealed_calls.csv').iloc[0].to_dict()
    assert digest(list((KEY/'timing').glob('*.npz')))==pd.read_csv(ROOT/'results/S510/sealed_inputs.csv').set_index('group').loc['order'].to_dict()
    manifest=pd.read_csv(KEY/'packets.csv')
    rows=[]
    for i,grp in manifest.groupby('index'):
        fname=f'{i:03d}.npz'
        with np.load(CALL/'paths'/fname)as z,np.load(KEY/'timing'/fname)as b:
            eligible=grp[grp.kept>=2]
            assert len(z.files)==len(eligible)*len(METHODS)
            for r in eligible.itertuples():
                j=r.trial
                pi=b[f'{j}_perm'];tick=b[f'{j}_tick']
                assert len(tick)==len(pi)==r.kept and (np.diff(tick)>0).all()
                for k in METHODS:
                    rows.append(dict(index=i,trial=j,person=r.person,mode=r.condition,phase=r.phase,n=r.n,
                       kept=r.kept,cropped=int(r.n!=r.kept),method=k,**evaluate(z[f'{j}_{k}'],pi)))
    return manifest,pd.DataFrame(rows)


def summary():
    manifest,d=read()
    d.to_csv(CALL/'bytrial.csv.gz',index=False)
    counts=[];profiles=[];stats=[]
    for (phase,k),v in d.groupby(['phase','method']):
        a=manifest[manifest.phase==phase]
        for tag,h in [('all',v),*v.groupby('mode')]:
            people=h.groupby('person')[['valid','route','complete','adjacent','first','last','expected_order','expected_edge']].mean()
            total=len(a if tag=='all'else a[a.condition==tag])
            base=dict(phase=phase,mode=tag,method=k,people=len(people),all_bags=total,eligible=len(h))
            complete_source=int(((h.complete==1)&(h.cropped==0)).sum())
            counts.append(dict(**base,returned=h.valid.sum(),routes=h.route.sum(),first=h['first'].sum(),last=h['last'].sum(),
              full=h.complete.sum(),conditional=h.complete.mean(),complete_original=complete_source,
              all_original=complete_source/total,successful_cropped=(h.complete*h.cropped).sum(),
              possible_edges=(h.kept-1).sum(),adjacent=h.transitions.sum(),edge_fraction=h.transitions.sum()/(h.kept-1).sum(),
              chance_count=h.expected_order.sum(),chance_edges=((h.kept-1)*h.expected_edge).sum()))
            I=idx(k,[0]*len(people),seed=510)
            for metric,col in people.items():
                stats.append(dict(**base,metric=metric,**interval(col.to_numpy(),I)))
        for (n,c),t in v.groupby(['kept','cropped']):
            profiles.append(dict(phase=phase,method=k,supported=n,cropped=c,bags=len(t),full=t.complete.sum(),
                           routes=t.route.sum(),edges=t.transitions.sum(),possible=len(t)*(n-1),expected=t.expected_order.sum()))
    tab(510,'counts',counts);tab(510,'intervals',stats);tab(510,'length',profiles)
    b=pd.DataFrame(counts)
    print(b[b['mode']=='all'][['phase','method','eligible','routes','first','full','conditional',
         'complete_original','edge_fraction','chance_count']].round(6).to_string(index=False))


if __name__=='__main__':summary()
