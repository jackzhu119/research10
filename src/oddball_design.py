"""S288a. Nominal five by forty design independent of target digit and response.
Assess all nonstandard records separately. Use only complete nominal designs
for the first transfer analysis, with no exclusion by response, brain signal
or exact schedule. Never present subject codes in an aggregated release.
"""
from collections import Counter
from pathlib import Path
from itertools import permutations
import sys
import numpy as np
import pandas as pd
from replay_orders import VIS,CORE,AUD,events,ROOT,unpack
TASKS={CORE:'P3',VIS:'VisualOddball',AUD:'AuditoryOddball'}
PERM=np.array(list(permutations(range(5))))
def selected(k,p):
    return '_task-'+TASKS[k]+'_'in p
def view(base,k):
    for scope in ('ref','rep'):
        for p,b in events(base,k,scope):
            if selected(k,p):yield scope,p,unpack(b)
def marks(q,k):
    if k==CORE:q=q[q.trial_type=='stimulus']
    v=pd.to_numeric(q.value,errors='coerce')
    if k==AUD:sub=v.isin((70,80))
    else:sub=(v//10).between(1,5)&(v%10).between(1,5)
    s=q[sub].copy()
    return s,v[sub].to_numpy(int)
def nominal(k,n):
    # The initial 10-item sequence is outside the nominal five blocks of
    # 40. This is a row rule and isn't inferred from the target schedule.
    if n==200:return np.arange(200).reshape(5,40)
    if k==VIS and n==210:return np.arange(10,210).reshape(5,40)
    return None

def diagnose(s,v,k):
    n=len(s)
    if k==AUD:
        return dict(standard=int(n==985),tones=len(np.unique(v)),rare=int(np.sum(v==70)))
    a=v%10-1;t=v//10-1
    order=nominal(k,n)
    if n>0:
        z=s.onset.to_numpy(float)
        spacing=np.diff(z)
        index=np.argsort(-spacing,kind='stable')
        lengths=np.diff(np.sort(np.r_[0,n,index[:5]+1]))
    else:lengths=np.array([],int)
    common=dict(standard=int(order is not None),complete_gaps_40=int((lengths==40).sum()))
    if order is None:return common
    m=a[order];y=t[order]
    win=z[order];times=np.diff(win)
    sep=win[1:,0]-win[:-1,-1]
    if n==210:sep=np.r_[win[0,0]-z[9],sep]
    start=set(order[:,0])-{0}
    return dict(**common,
        gap_match=set(index[:len(start)]+1)==start,
        max_within=times.max(),min_within=times.min(),min_between=sep.min(),
        balanced=np.all(np.sort(m,1)==np.repeat(np.arange(5),8)),
        constant=np.all(y==y[:,:1]),permutation=np.array_equal(np.sort(y[:,0]),np.arange(5)),
        initial_count=int(n==210),initial_constant=int(n==210 and len(set(t[:10]))==1),
        initial_balanced=int(n==210 and np.array_equal(np.sort(a[:10]),np.repeat(np.arange(5),2))),
        range_max=np.max([np.ptp(np.bincount(q,minlength=5))for q in m]))

def controls(m,t):
    # One matrix of physical letters and one label per block.
    z=(m==t[:,None])
    k=np.arange(5)
    rep=np.array([[(q[1:][q[1:]==q[:-1]]==r).sum()for r in k]for q in m])
    def best(value):
        top=value==value.max(1,keepdims=True)
        return (top[np.arange(len(t)),t]/top.sum(1)).mean()
    def arg(x):return best(np.column_stack([(x==j).sum(1)for j in k]))
    counts=np.stack([np.bincount(q,minlength=5)for q in m])
    keep=(counts[np.arange(5),PERM]==8).all(1)
    n=keep.sum()
    aligned=(PERM==t).all(1)
    true=(keep&aligned).any()
    compatible=counts==8
    single=np.divide(compatible[np.arange(5),t],compatible.sum(1),where=compatible.sum(1)>0,
                      out=np.zeros(5))
    if n>0:
        v=np.eye(5)[PERM[keep]].sum(0)
        w=v==v.max(1,keepdims=True)
        position=(w[np.arange(5),t]/w.sum(1)).mean()
        forced=((v[np.arange(5),t]==n)).sum()
    else:position=0.;forced=0
    return dict(eligible=n,truth_in_set=true,unique=(n==1 and true),full_credit=true/max(1,n),
                by_count=single.mean(),assignment=position,forced=forced,
                matches=np.sum((counts[np.arange(5),t]==8)),
                max_error=np.max(abs(counts[np.arange(5),t]-8)),
                target_count_min=z.sum(1).min(),target_count_max=z.sum(1).max(),
                first=z[:,0].mean(),last=z[:,-1].mean(),
                first5=arg(m[:,:5]),last5=arg(m[:,-5:]),many=arg(m),
                repeat_most=best(rep),repeat_least=best(-rep),
                target_adjacency=(z[:,1:]&z[:,:-1]).sum()/5,
                total_adjacency=(m[:,1:]==m[:,:-1]).sum()/25)

def summarize(base):
    dst=ROOT/'results/S288';record=base/'s288a'
    for f in dst,record:f.mkdir(mode=0o700,parents=True,exist_ok=True)
    rows=[];displays={};baselines=[];inventory=[]
    for k in TASKS:
        for scope,p,q in view(base,k):
            s,v=marks(q,k);j=p.split('/')[0]
            info=diagnose(s,v,k)
            rows.append(dict(dataset=k,scope=scope,person=j,stimuli=len(v),**info))
            inventory.append(dict(dataset=k,stimuli=len(v),**info))
            if k!=AUD and info['standard']:
                idx=nominal(k,len(v))
                m=v[idx]%10-1;t=v[idx[:,0]]//10-1
                displays[k,j]=m,t
                baselines.append(dict(dataset=k,person=j,scope=scope,**controls(m,t)))
    d=pd.DataFrame(rows)
    d.to_csv(record/'designs.csv',index=False)
    d.groupby(['dataset','stimuli']).size().rename('records').to_csv(dst/'lengths.csv')
    parts=[]
    for k,g in d.groupby('dataset'):
        a=g[g.standard==1]
        parts.append(dict(dataset=k,files=len(g),total=int(g.stimuli.sum()),standard=len(a),excluded=len(g)-len(a),
            nominal_rows=int(a.stimuli.sum()),**{col:pd.to_numeric(a[col],errors="coerce").astype(float).sum(min_count=1)for col in
            ('permutation','balanced','constant','gap_match','initial_count','initial_balanced','initial_constant')},
            max_internal=a.max_within.max(),min_break=a.min_between.min(),rare=g.rare.sum(min_count=1)))
    r=pd.DataFrame(parts)
    print(r.T);r.to_csv(dst/'cohorts.csv',index=False)
    z=[]
    for (k,j),(m,t) in displays.items():
        q=VIS if k==CORE else CORE
        tr=[(v,y)for (s,i),(v,y)in displays.items()if s==q]
        trm=np.stack([a for a,b in tr]);trt=np.stack([b for a,b in tr])
        votes=np.eye(5)[trt].sum(0)
        h=votes==votes.max(1,keepdims=True)
        pos=(h[np.arange(5),t]/h.sum(1)).mean()
        freq=np.sum((trt[:,None,:]==PERM).all(2),0)
        best=freq==freq.max()
        ranked=(t==PERM).all(1)
        order=(trt==t).all(1)
        words=trm.reshape(-1,40)
        nn=(m[:,None]!=words).sum(2)
        ties=nn==nn.min(1,keepdims=True)
        near=((t[:,None]==trt.ravel())*ties).sum(1)/ties.sum(1)
        z.append(dict(dataset=k,person=j,reference=q,slot=pos,exact_credit=(ranked*best).sum()/best.sum(),
            covered=order.any(),words_exact=(nn.min(1)==0).sum(),min_hamming=nn.min(),closest=near.mean(),
            sequences=(m==trm).all((1,2)).any(),cue_digits=''.join(map(str,t))))
    h=pd.DataFrame(z).merge(pd.DataFrame(baselines),on=['dataset','person'])
    h.to_csv(record/'shortcuts.csv',index=False)
    scores=h.groupby('dataset').mean(numeric_only=True)
    scores['distinct_trajectories']=h.groupby('dataset').cue_digits.nunique()
    scores.to_csv(dst/'shortcuts.csv');print(scores.T)
    freq=h.groupby(['dataset','eligible']).agg(records=('person','size'),consistent=('truth_in_set','sum'),
             forced=('forced','sum'),max_error=('max_error','max'))
    freq.to_csv(dst/'count_filter.csv')
    print(freq.to_string())
    counts=h.groupby(['dataset','cue_digits']).size().rename('count')
    print(counts.groupby('dataset').max())
    return d,h
if __name__=='__main__':summarize(Path(sys.argv[1]))
