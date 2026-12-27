"""S473. Verify locked predictions before reading evaluator-only BI2015b roles."""
import hashlib
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from paired_choices import evaluate
from paired_response import pair_test
from paired_exposure import exposures,by_pair,compare,corrected

OUT=BASE/'s473out'

def run():
    for r in pd.read_csv(ROOT/'results/S473/blind_receipt.csv').itertuples():
        f=OUT/r.name
        assert f.stat().st_size==r.bytes and hashlib.sha256(f.read_bytes()).hexdigest()==r.sha256
    with np.load(OUT/'blind.npz',allow_pickle=False)as z:P=dict(z)
    a=exposures('bi2015b')
    np.testing.assert_array_equal(P.pop('source'),a.source)
    np.testing.assert_array_equal(P.pop('ordinal'),a.ix)
    np.testing.assert_array_equal(P.pop('route'),a.clean)
    sel=a.good&(a.kind==2)
    assert sel.sum()==2654
    M={};V={}
    for name,p in P.items():
        e=evaluate(p[sel],a.role[sel],a.clean[sel])
        for key,x in e.items():
            M.setdefault(key,{})[name]=np.zeros(len(sel))
            M[key][name][sel]=x
        base=P[name.split('_')[0]+'_baseline']
        V[name]=(p!=base).any((1,2,3))
    full=pd.DataFrame(M['joint'])
    full['swapped']=M['swapped']['difference_baseline']
    full['pair']=a.pair;full['session']=a.session;full['source']=a.source;full['ix']=a.ix
    full[sel].to_csv(OUT/'evaluation.csv.gz',index=False)
    for k,m in [('A',36),('B',36),('joint',900),('unordered',450)]:
        np.testing.assert_allclose(M[k]['difference_uniform'][sel],1/m,rtol=0,atol=1.e-14)
    scores=[];effects=[];changes=[]
    for support,mask in [('primary',sel&(a.pair!=1)),('all',sel),('clean',sel&(a.pair!=1)&a.cleanfile),
                         ('chronological',sel&(a.pair!=1)&a.chronological)]:
        meta=dict(sample=support,groups=int(mask.sum()),sessions=len(set(a.source[mask])))
        for metric,raw in M.items():
            b=by_pair(a,raw,mask)
            keys=[]
            if metric=='joint':
                b['swapped']=by_pair(a,{'x':full['swapped'].to_numpy()},mask).x
                keys=[('difference_baseline',k,'base_vs_'+k)for k in ['swapped','difference_pre',
                          'difference_uniform','sum_baseline']]
                for h in ['difference','sum']:
                    for name in ['explicit','clock','hidden','shared','disjoint']:
                        k=h+'_'+name
                        keys.append((k,h+'_baseline',k+'_delta'))
                        changes.append(dict(**meta,head=k,compared_to=h+'_baseline',changed=V[k][mask].sum(),
                            corrected=np.maximum(raw[k][mask]-raw[h+'_baseline'][mask],0).sum(),
                            lost=np.maximum(raw[h+'_baseline'][mask]-raw[k][mask],0).sum()))
                if support=='primary':pv=pair_test((b.difference_baseline-b.swapped).to_numpy())
            u,v=compare(dict(**meta,metric=metric),b,keys,473)
            for row in u:
                x=full['swapped'].to_numpy()if row['method']=='swapped'else raw[row['method']]
                row['pooled_hits']=x[mask].sum()
            scores.extend(u);effects.extend(v)
    primary=corrected([x.copy()for x in effects if x['sample']=='primary'and x['contrast']in
                      ['base_vs_swapped','base_vs_difference_pre','base_vs_difference_uniform']])
    assert len(primary)==3
    for r in primary:r['pair_reversal_p']=pv if r['right']=='swapped'else ''
    for k,rows in [('accuracy',scores),('effects',effects),('changes',changes),('primary',primary)]:
        tab(473,k,rows)
    d=pd.DataFrame(scores)
    print(d.query("sample=='primary'").pivot(index='method',columns='metric',values='estimate').round(5).to_string())
    print(pd.DataFrame(primary).round(7).to_string(index=False))
if __name__=='__main__':run()
