"""S470. Resolve whole-bag vs known repetition discrepancies without changing either assay."""
import numpy as np
from first_order import BASE,tab
from command_traces import load
from portable_parity import original
from bci_audit import trace,hidden,top,grouped_trace
from relative_times import OFFSETS
from common_commands import OUT

def verify(dev):
    a=load(dev);n=len(a.y)
    S=np.random.default_rng([462,1 if dev=='PC'else 2]).random((n,60)).argsort(1)
    with np.load(BASE/'s470out'/(dev+'.npz'))as r:
        whole=r['observed']
    parts=np.empty_like(whole)
    rev=np.empty_like(whole)
    check=np.empty_like(whole)
    for i,(x,t)in enumerate(original(dev,a)):
        order=S[i].argsort()
        assert (np.diff(t[order])[11::12]>len(OFFSETS)).all()
        cut=[order[j:j+12]for j in range(0,60,12)]
        for idx in cut:
            v=trace(x[idx])
            parts[i,idx]=v
            root=trace(x[idx,::-1])[:,1]==0
            rev[i,idx]=np.column_stack([root,v[:,1]])
        np.testing.assert_array_equal(grouped_trace(x,S[i]//12),parts[i])
        d=t[:,None]-t[None,:]
        covered=(d>0)&(d<=len(OFFSETS)-1-3)
        check[i,:,0]=~covered.any(1)
        gap=np.where(covered,d,10000).min(0)
        check[i,:,1]=np.where(gap==10000,0,gap)
    with np.load(OUT/(dev+'.npz'))as f:baseline=top(f['schedule_real'])
    observed=a.C[:,0]
    rows=[]
    for k,X in [('native',observed),('same_groups_reverse',rev),
                ('same_groups_direct',parts),('whole',whole),('expected_clock',check)]:
        q=top(hidden(X,a.membership,a.y,a.people,a.fold))
        rows.append(dict(device=dev,mode=k,n=len(q),incoming_diffs=np.sum(X[:,:,0]!=observed[:,:,0]),
            outgoing_diffs=np.sum(X[:,:,1]!=observed[:,:,1]),incoming_errors=np.sum(X[:,:,0]!=check[:,:,0]),
            outgoing_errors=np.sum(X[:,:,1]!=check[:,:,1]),changed_top=np.sum((q!=baseline).any(1)),
            hits=q[np.arange(n),a.y].sum(),difference_from_grouped=np.sum((X!=parts).any(2))))
    np.testing.assert_array_equal(check,a.C[:,1])
    return rows

if __name__=='__main__':
    import pandas as pd
    rows=verify('PC')+verify('VR')
    print(pd.DataFrame(rows).to_string(index=False))
    tab(470,'grouping',rows)
