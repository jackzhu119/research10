"""S108. Evaluate all clock-consistent possibilities without reconciling the archive."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from hidden_trial import origins,candidates,recover,schedule,fingerprint,deepcopy
from precision_eval import sequences,ROOT

def evaluate(b,r,segment,source,synthetic):
    a=b.projected('C')
    starts=origins(b,r,a)
    which=np.flatnonzero(a.run==r)
    true=None
    if synthetic:
        assert r==1 and len(which)==25
        target=which[0]
        hidden=a.x[target]
        true=a.command[target];which=which[1:]
    else:hidden=segment
    assert len(which)==24
    visible=[(a.x[i],a.command[i]) for i in which]
    recorded=np.column_stack([b.actual[which],b.n[which]])
    order=schedule([k for _,k in visible],b.dim)
    logs=[];details=[]
    for h in sorted({2,b.dim*2} if synthetic else {2}):
        preds=candidates(hidden,starts,visible[:h])
        ok=[q.compatible(recorded[:h,1]) for q in preds]
        accepted=[q for q,mask in zip(preds,ok,strict=True) if mask]
        labels={q.label for q in accepted}
        held=[q.remaining(visible[h:]) for q in accepted]
        joint=[np.sum(np.all(x==recorded[h:],axis=1)) for x in held]
        clocks=[np.sum(x[:,1]==recorded[h:,1]) for x in held]
        status=('inconsistent' if not labels else 'absent' if labels=={0} else
                'ambiguous_presence' if 0 in labels else 'unique' if len(labels)==1 else 'ambiguous_prompt')
        supported=bool(labels)
        outcome=supported and all(np.array_equal(x,held[0]) for x in held)
        eq=supported and all(fingerprint(x.memory)==fingerprint(accepted[0].memory) and
                np.array_equal(x.memory.affine(),accepted[0].memory.affine()) for x in accepted)
        row=dict(**b.fields(),source=source,run=r,h=h,status=status,trials=24,observations=1,supported=int(supported),
               hidden=len(hidden),possibilities=len(accepted),same_state=int(eq),same_predictions=int(outcome),
               evaluated=(24-h)*int(supported),low=min(joint,default=0),high=max(joint,default=0),
               timing_low=min(clocks,default=0),timing_high=max(clocks,default=0),
               unique=int(status=='unique'),schedule_resolved=int(order is not None))
        if synthetic:
            row.update(covered=int(true in labels),recovered=int(labels=={true}),
                   correct_state=int(eq and true in labels),schedule_hit=int(order==true))
        else:
            row.update(tested=len(preds),scheduled=order,possible_commands='|'.join(map(str,sorted(labels))) or '?')
            for q,valid in zip(preds,ok,strict=True):
                full=np.vstack([q.prefix,q.remaining(visible[h:])])
                code,tick=full.T
                good=(code==recorded[:,0])&(tick==recorded[:,1])
                details.append(dict(source=source,history=q.initial,hidden_prompt=q.label,hidden_duration=len(hidden),
                           simulated_tick=q.hidden_tick,simulated_edge=q.hidden_side,plausible=q.plausible,accepted=valid,
                           clocks=int((tick==recorded[:,1]).sum()),joint=int(good.sum()),held=int(good[h:].sum()),
                           all_times=bool(q.plausible and np.array_equal(tick,recorded[:,1]))))
        logs.append(row)
    return logs,details

def unit(job):
    base,cache,group=job
    out=[]
    for b in sequences(base,cache,group,False):
        if not b.eligible or np.sum(b.run==1)!=25:continue
        a,_=evaluate(b,1,None,'synthetic',True)
        out.extend(a)
    return out

def run(base,cache,raw,dest,workers):
    t=pd.read_csv(ROOT/'results/S27/source.csv')
    jobs=[(base,cache,q) for _,q in t.groupby('person')]
    with ProcessPoolExecutor(workers) as pool:z=pd.DataFrame([r for vals in pool.map(unit,jobs) for r in vals])
    assert len(z[z.h==2])==467
    dest.mkdir(exist_ok=True,parents=True)
    cols=['observations','supported','unique','covered','recovered','correct_state','same_state',
          'same_predictions','evaluated','low','high','timing_low','timing_high','schedule_resolved','schedule_hit']
    for name,idx in [('synthetic',['axis','h','status']),('pooled',['h'])]:
        z.groupby(idx)[cols].sum().reset_index().to_csv(dest/(name+'.csv'),index=False)
    print(z.groupby(['axis','h'])[['observations','supported','unique','recovered','correct_state','evaluated','low','high','schedule_hit']].sum().to_string())
    logs=[];allrows=[]
    for r in t[(t.n==24)&(t.slack==4000)].itertuples():
        q=t[(t.person==r.person)&(t.session==r.session)&(t.axis==r.axis)&(t.native_task==r.native_task)].sort_values('native_run')
        b,=sequences(base,cache,q,False)
        index=list(q.source).index(r.source)+1
        segment=recover(r,raw)
        w,x=evaluate(b,index,segment,r.source,False)
        logs.extend(w);allrows.extend(x)
    tbl=pd.DataFrame(logs);detail=pd.DataFrame(allrows)
    assert len(tbl)==4
    tbl.to_csv(dest/'missing.csv',index=False);detail.to_csv(dest/'paths.csv',index=False)
    print(tbl[['source','hidden','scheduled','status','possible_commands','possibilities','same_state','low','high']].to_string(index=False))
    print(detail[detail.accepted|detail.all_times].to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
