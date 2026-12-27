"""S512. Reference-free clock prediction vs actual blind chronology and physical timing."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import ROOT,tab
from chain_opportunity import KEY,OUT
from typing_packets import digest
from chain_score import observe
from appliance_eeg import idx,interval


def job(arg):
    b,rows=arg
    name=f'{b:04d}.npz'
    results=[]
    with np.load(KEY/'timing'/name)as key,np.load(OUT/'calls'/name)as calls:
        for a in rows:
            j=a['key']
            t=key[f'{j}_tick']
            pi=key[f'{j}_perm']
            e=key[f'{j}_grid']
            for k in ['recorded','white']:
                f=f'{j}_{k}'
                q=observe(calls,f,pi)
                edges=calls[f+'_edges']
                if len(edges):
                    i,l,s=edges.T
                    g=t[pi[l]]-t[pi[i]]
                    hit=sum(np.sum((g[s==p,None]==(e[p:]-e[:-p])[None,:]).all(1))for p in np.unique(s))
                else:hit=0
                matched=(q['path']==1 and q['p']==a['physical_p']and q['q']==a['physical_q'])
                results.append(dict(**a,kind=k,correct_edges=hit,factor=int(matched),**q))
    return results


def run():
    assert digest(sorted((KEY/'timing').glob('*.npz')))==pd.read_csv(ROOT/'results/S512/inputs.csv').set_index('kind').loc['time'].to_dict()
    assert digest(sorted((OUT/'calls').glob('*.npz')))==pd.read_csv(ROOT/'results/S512/seal.csv').iloc[0].to_dict()
    d=pd.read_csv(KEY/'roster.csv')
    jobs=[(b,a.to_dict('records'))for b,a in d[d.kept>=2].groupby('batch')]
    with ProcessPoolExecutor(3)as pool:
        calls=pd.DataFrame([x for items in pool.map(job,jobs,chunksize=6)for x in items])
    assert len(calls)==2*13494
    calls.to_csv(OUT/'matched.csv.gz',index=False)
    stats=[];precision=[]
    gcols=['study','kind']
    for (tag,name),v in calls.groupby(gcols):
        for gr,w in [('all',v),('opportunity',v[v.opportunity==1]),('none',v[v.opportunity==0])]:
            if not len(w):continue
            p=w.groupby('person')[['path','first','exact','adjacent','phase_average','factor']].mean()
            base=dict(study=tag,kind=name,scope=gr,people=len(p),packets=len(w))
            precision.append(dict(**base,opportunity=w.opportunity.sum(),attempts=w.path.sum(),full=w.exact.sum(),
                   intact=(w.exact*(w.n==w.kept)).sum(),fraction=w.exact.mean(),correct_factor=w.factor.sum(),
                   rigid=w.rigid.sum(),expected=w.phase_average.sum(),transitions=w.native_edges.sum(),
                   max_transitions=(w.kept-1).sum(),edges=w.edges.sum(),physical=w.correct_edges.sum(),
                   possible=w.nominal_edges.sum()))
            I=idx(tag,[0]*len(p),seed=512)
            for k,x in p.items():stats.append(dict(**base,metric=k,**interval(x.to_numpy(),I)))
    tab(512,'performance',precision);tab(512,'participants',stats)
    s=calls.groupby(gcols+['status','physical_p','physical_q','p','q','choices']).agg(cases=('kept','size'),
            attempts=('path','sum'),full=('exact','sum'),expected=('phase_average','sum'),edges=('edges','sum'),
            physical=('correct_edges','sum'),available=('nominal_edges','sum')).reset_index()
    tab(512,'structure',s)
    fields=['opportunity','path','exact','factor','edges','correct_edges','nominal_edges','native_edges']
    print(calls[calls.kind=='recorded'].groupby('study')[fields[:7]].sum().to_string())
    print(calls.groupby(['kind','opportunity'])[fields[1:]].sum().to_string())


if __name__=='__main__':run()
