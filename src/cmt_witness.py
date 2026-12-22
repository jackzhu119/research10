from pathlib import Path
import sys
import numpy as np,pandas as pd
from collections import Counter
from clock_inverse import ticks,ClockIndex,votes
from cmt_schedule import ROOT

def schedule(base):
    f=base/'ms/CMT-Behavior'
    data=pd.concat([pd.read_csv(p,sep='\t',usecols=['TargetTrigHW','GoTrigHW'],dtype=str)for p in sorted(f.glob('*/beh/*_beh.tsv'))],ignore_index=True)
    a=data[['TargetTrigHW','GoTrigHW']].map(ticks).to_numpy(dtype=np.int64)
    assert a.shape==(12852,2)
    return a
def replay(folder):
    records=[];s=[];cuts=[0]
    for path in sorted(folder.glob('p??.anchors')):
        a=pd.read_csv(path)
        for _,g in a.groupby('segment'):
            records.append(g)
            cuts.append(cuts[-1]+len(g))
    ref=pd.concat(records,ignore_index=True)
    assert len(ref)==25656
    # The solver receives just two integer columns and segment boundaries.
    return ref,ref[['sample','kind']].to_numpy(),cuts
def pairs(observed,cuts):
    return np.concatenate([np.flatnonzero((observed[i:j-1,1]==1)&(observed[i+1:j,1]==2))+i for i,j in zip(cuts,cuts[1:])])
def match(x,observed,cuts,k):
    """No source ID, condition, or paths are passed in this function."""
    keys=np.array([i+np.arange(k)for i in range(len(x)) if i%42+k<=42])
    words=x[keys].reshape(len(keys),2*k)
    index=ClockIndex(words)if k>1 else None
    results=[];queries=[];hits=[]
    for i,j in zip(cuts,cuts[1:]):
        for q in range(i,j-2*k+1):
            word=observed[q:q+2*k]
            if not ((word[::2,1]==1).all()and(word[1::2,1]==2).all()):continue
            if k==1:
                assert word[1,0]>word[0,0]
                n=m=len(words);sel=[]
            else:
                sel,m=index.query(word[:,0]);n=len(sel)
                queries.append((q+2*np.arange(k),keys[sel]))
            results.append((q,m,n,keys[sel[0],0]if n==1 else -1))
    b=pd.DataFrame(results,columns=['row','prefilter','n','key'])
    ptr,no,dup=votes(len(observed),queries)
    return b,ptr,no,dup,len(keys)
def grade(solver,t,observed,cuts,metadata):
    q,ptr,no,dup,total=solver
    paired=pairs(observed,cuts)
    chosen=paired[ptr[paired]>=0]
    qkey=ptr[chosen];session=t.person.values[qkey]
    card=dict(queries=len(q),words=total,brute=len(q)*total,retained=q.prefilter.sum(),
          unique=(q.n==1).sum(),ambiguous=(q.n>1).sum(),incompatible=(q.n==0).sum(),pairs=len(paired),
          assigned=len(chosen),uncovered=(no[paired]==0).sum(),conflicting=(no[paired]>1).sum(),reverse_conflicts=dup,
          behavior_missing=len(t)-len(chosen))
    a=pd.DataFrame(dict(row=chosen,key=qkey,person=metadata.person.values[chosen],segment=metadata.segment.values[chosen],
                        target=observed[chosen,0],go=observed[chosen+1,0],block=t.block.values[qkey],trial=t.trial.values[qkey]))
    a['participant_ok']=session==a.person
    a['digit_target']=t.y.values[qkey]+1==metadata.held_digit.values[chosen]
    a['digit_go']=t.y.values[qkey]+1==metadata.held_digit.values[chosen+1]
    a['covered']=t.coverage.values[qkey]
    a['previous_confirmed']=t.linked.values[qkey]
    a['same']=(t.segment.values[qkey]==a.segment)&a.participant_ok&(t.go.values[qkey]==a.go)&(t.target.values[qkey]==a.target)
    a['new']=~a.covered
    for name in ['participant_ok','digit_target','digit_go','covered','previous_confirmed','same','new']:
        card[name]=a[name].sum()
    card['disagree']=(a.covered&~a.same).sum()
    card['unrecovered_confirmed']=t.linked.sum()-a.previous_confirmed.sum()
    return a,card
def main(base):
    folder=base/'s257'
    out=ROOT/'results/S257';out.mkdir(exist_ok=True)
    x=schedule(base);metadata,obs,cuts=replay(folder)
    # All mapping decisions, including conflicts, fixed before comparing with keys.
    raw=[match(x,obs,cuts,k) for k in [1,2,3]]
    for k,(q,ptr,no,dup,total) in enumerate(raw,1):
        q.to_csv(folder/f'queries{k}.csv',index=False)
        np.savez_compressed(folder/f'inverse{k}.npz',ptr=ptr,no=no)
    t=pd.read_csv(base/'s254/paired.csv')
    rows=[];support=[]
    for k,result in enumerate(raw,1):
        a,n=grade(result,t,obs,cuts,metadata)
        rows.append(dict(pairs_per_witness=k,**n))
        a.to_csv(folder/f'checked{k}.csv',index=False)
        q=result[0]
        support.extend(dict(pairs_per_witness=k,candidates=v,count=count)for v,count in Counter(q.n).items())
    m=pd.DataFrame(rows);m.to_csv(out/'support.csv',index=False)
    pd.DataFrame(support).sort_values(['pairs_per_witness','candidates']).to_csv(out/'multiplicity.csv',index=False)
    print(m.T.to_string())
    p=a[a.participant_ok &a.digit_target&a.digit_go]
    new=p[p.new]
    if len(new):
        print(new.groupby(['person','block','segment']).trial.agg(['size','min','max']).to_string())
    q=p.sort_values(['person','key'])
    z=q[q.person.eq(q.person.shift())&q.segment.lt(q.segment.shift())]
    rec=dict(confirmed=len(p),additional=len(new),additional_people=new.person.nunique(),
        reversed_segments=len(z),confirmed_prior=p.previous_confirmed.sum(),
        complete=(p.groupby('person').size()==378).sum(),
        missing=len(t)-len(p),unknown_overlap=((t.coverage&~t.linked)&t.index.isin(p.key)).sum())
    print(rec)
    pd.DataFrame([rec]).to_csv(out/'resolution.csv',index=False)

if __name__=='__main__':main(Path(sys.argv[1]))
