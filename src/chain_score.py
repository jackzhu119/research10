"""S511. Evaluate saved order and edge calls after sealing."""
import numpy as np
import pandas as pd
from first_order import ROOT,tab
from chain_calls import OUT,TYPES
from typing_packets import digest,KEY
from appliance_eeg import idx,interval


def observe(a,key,pi):
    n=len(pi)
    assert np.array_equal(np.sort(pi),np.arange(n))
    path=a[key+'_path']
    status=a[key+'_status'].item()
    h=a[key+'_edges']
    p,q,t,margin=a[key+'_meta']
    p,q,t=int(p),int(q),int(t)
    attempt=status=='ok'
    if attempt:
        assert np.array_equal(np.sort(path),np.arange(n))and t>=1
        actual=pi[path]
        neighbors=(np.diff(actual)==1).sum()
        first=int(actual[0]==0)
        exact=int(neighbors==n-1)
    else:
        assert np.all(path==-1)
        first=neighbors=exact=0
    lag=pi[h[:,1]]-pi[h[:,0]]
    # Observed gap of every hypothesized shortest match, independent of the
    # graph-derived number of chains.
    step=h[:,2]==p
    return dict(status=status,p=p,q=q,choices=t,edges=len(h),short=int(step.sum()),
          two=int((lag==2).sum()),short_two=int(((lag==2)&step).sum()),
          short_correct=int(((lag==q)&step).sum()),consistent=int((lag*p==q*h[:,2]).sum())if q>0 else 0,
          path=int(attempt),first=first,exact=exact,native_edges=neighbors,adjacent=neighbors/(n-1),
          rigid=int(t==1),phase_average=(1/t if t and attempt else 0),margin=margin)


def run():
    assert digest(list((OUT/'calls').glob('*.npz')))==pd.read_csv(ROOT/'results/S511/seal.csv').iloc[0].to_dict()
    assert digest(list((KEY/'timing').glob('*.npz')))==pd.read_csv(ROOT/'results/S510/sealed_inputs.csv').set_index('group').loc['order'].to_dict()
    manifest=pd.read_csv(KEY/'packets.csv')
    rows=[]
    for i,t in manifest.groupby('index'):
        f=f'{i:03d}.npz'
        with np.load(KEY/'timing'/f)as k,np.load(OUT/'calls'/f)as v:
            for a in t[t.kept>=2].itertuples():
                j=a.trial;pi=k[f'{j}_perm']
                assert len(pi)==a.kept
                for name in TYPES:
                    rows.append(dict(index=i,trial=j,phase=a.phase,mode=a.condition,person=a.person,n=a.n,kept=a.kept,
                       method=name,**observe(v,f'{j}_{name}',pi)))
    d=pd.DataFrame(rows)
    d.to_csv(OUT/'bytrial.csv.gz',index=False)
    counts=[];stats=[]
    for (phase,k),x in d.groupby(['phase','method']):
        for tag,g in [('all',x),*x.groupby('mode')]:
            den=manifest[manifest.phase==phase]
            if tag!='all':den=den[den.condition==tag]
            people=g.groupby('person')[['path','first','exact','adjacent','rigid','phase_average']].mean()
            I=idx(k,[0]*len(people),seed=511)
            header=dict(phase=phase,mode=tag,method=k,people=len(people),annotated=len(den),eligible=len(g))
            intact=(g.exact*(g.n==g.kept)).sum()
            counts.append(dict(**header,attempt=g.path.sum(),exact=g.exact.sum(),rate=g.exact.mean(),intact=intact,
                    all_rate=intact/len(den),hits=g.native_edges.sum(),total=(g.kept-1).sum(),
                    rigid=g.rigid.sum(),expected_phase=g.phase_average.sum(),short=g.short.sum(),second=g.short_two.sum(),
                    possible_second=(g.kept-2).sum(),second_precision=g.short_two.sum()/g.short.sum()if g.short.sum()else np.nan,
                    second_recall=g.short_two.sum()/(g.kept-2).sum(),edges=g.edges.sum(),consistent=g.consistent.sum()))
            for name,c in people.items():stats.append(dict(**header,metric=name,**interval(c.to_numpy(),I)))
    tab(511,'endpoints',counts);tab(511,'intervals',stats)
    detail=d.groupby(['phase','method','status','p','q','choices']).agg(bags=('index','size'),correct=('exact','sum'),
                min_n=('kept','min'),max_n=('kept','max'),mean_edges=('edges','mean')).reset_index()
    tab(511,'structure',detail)
    r=pd.DataFrame(counts)
    print(r[r['mode']=='all'][['phase','method','eligible','attempt','exact','intact','rigid',
           'expected_phase','short','second_precision','second_recall']].round(5).to_string(index=False))
    print(detail[detail.method=='real'].head(16).to_string(index=False))


if __name__=='__main__':run()
