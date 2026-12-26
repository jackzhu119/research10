"""Native Huebner display codes crossed with instructed group membership.

Marker positions in BrainVision files are one-based. Both onset streams are
retained. Reproduce the MOABB 1.5.0 optical-marker inclusion rule for comparison
only. Neither markers nor labels establish the physical display or attention.
"""
from collections import defaultdict,Counter
import json,re,sys
from pathlib import Path
from functools import lru_cache
from itertools import combinations
import numpy as np
import pandas as pd
from replay_orders import ROOT,events,unpack
from appliance import write_tables

LLP='nm000199'
MIX='nm000195'
K=(LLP,MIX)
NS=68
FULL=476
COLS=['group','mask','target','symbol']

def key(p):
    m=re.fullmatch(r'sub-([0-9]+)_ses-([0-9]+)_task-p300_run-([0-9]+)_events.tsv',Path(p).name)
    a,b,c=map(int,m.groups())
    return a,b,c

def stem(s,b,j):
    return f'sourcedata/subject{s:02}/matrixSpeller_Block{b+1}_Run{j+1}'

def markers(path,report=None):
    rows=[];keys=[]
    for line in path.read_bytes().splitlines():
        if not line.startswith(b'Mk'):continue
        i,v=line.split(b'=',1)
        keys.append(int(i[2:]))
        name,tag,time,*_=v.split(b',')
        if name in (b'Stimulus',b'Optic'):
            if name==b'Optic':
                assert tag.strip().replace(b' ',b'')==b'O1'
                event=500
            else:
                assert tag.startswith(b'S')
                event=int(tag[1:])
        else:
            event=-1
        rows.append((int(time)-1,event))
    if report is not None:
        report.update(repeated_index=int(len(set(keys))!=len(keys)),sequential_index=int(all(x==j+1 for j,x in enumerate(keys))),
                      tick_reversal=int(any(t[0]>u[0]for t,u in zip(rows,rows[1:]))))
    return rows

def frames(rows):
    z=[(t,s)for t,s in rows if s>0]
    head=[i for i,(t,s)in enumerate(z)if s in (21,22,10)]
    assert len(head)==FULL+1 and z[head[-1]][1]==10
    for a,b in zip(head,head[1:]):
        time,group=z[a];q=z[a+1:b]
        opt=[i for i,(_,s)in enumerate(q)if s==500]
        good=len(opt)==1 or (len(opt)==2 and opt[1]>0 and q[opt[1]-1][1]in (50,51,11))
        tick=q[opt[0]][0]if good else -1
        symbols=[s for _,s in q if 100<s<300]
        targets=[s-100 for s in symbols if s<200]
        ids=[s%100 for s in symbols]
        yield (time,group,tick,tuple(ids),tuple(targets),len(opt),tuple(e for _,e in q if e<100))

def masks(ids):
    return tuple(sum(1<<(x-1)for x in set(q))for q in ids)

def decode(data):
    """Return observed classes and code-design diagnostics for one character."""
    assert len(data)==NS
    g=tuple(x[1]for x in data);ids=[x[3]for x in data]
    n={r[0]for r in [x[4]for x in data]if len(r)==1}
    z=tuple(int(bool(x[4]))for x in data)
    seen=set(a for q in ids for a in q)
    sym=next(iter(n))if len(n)==1 else 0
    binary=np.array([[int(a in q)for a in sorted(seen)]for q in ids])
    eq=(binary==np.array(z)[:,None]).all(0)
    consistent=bool(sym and all((sym in q)==u for q,u in zip(ids,z)))
    dose=Counter((a,b)for a,b in zip(g,z))
    part=[x for x in data if x[1]==21]
    group_ids={u for x in part for u in x[3]}
    # The columns present in mixture 1 are candidates for informative symbols.
    ratios=Counter((sum(u in x[3]for x in part),sum(u in q for q in ids))for u in group_ids)
    counts=dict(full=sum(len(q)==len(set(q))==12 for q in ids),groups=int(g.count(21)==32 and g.count(22)==36),
       sorted_ids=sum(list(q)==sorted(q)for q in ids),target_hits=sum(z),distinct_symbols=len(n),
       size=len(seen),mix1_size=len(group_ids),mix1_equal=int(len(ratios)==1 and (12,16)in ratios),
       marker_multiple=sum(len(x[4])>1 for x in data),
       ratios=int(dose==Counter({(21,1):12,(21,0):20,(22,1):4,(22,0):32})),
       consistent=int(consistent),identified=int(consistent and eq.sum()==1),alternatives=int(eq.sum()),
       complete_optical=sum(x[2]>=0 for x in data),absent=sum(x[5]==0 for x in data),
       feedback=sum(x[5]==2 and x[2]>=0 for x in data))
    return dict(group=g,mask=masks(ids),target=z,symbol=sym),counts

def read(base,k):
    native=base/'s282aux'/k
    allfiles={x.relative_to(native).as_posix()for x in native.rglob('*.vmrk')}
    for scope in ('ref','rep'):
        for p,raw in events(base,k,scope):
            s,b,j=key(p)
            name=stem(s,b,j)+'.vmrk'
            allfiles.remove(name)
            schema={}
            data=list(frames(markers(native/name,schema)))
            assert len(data)==FULL
            d=unpack(raw)
            valid=[(n,x[2],int(any(100<a+100<=142 for a in x[4]))) for n,x in enumerate(data)if x[2]>=0]
            times=[t for _,t,y in valid]
            opt=[x[2]-x[0]for x in data if x[2]>=0]
            labels=[y for _,t,y in valid]
            bids=d['sample'].astype(int).to_list()
            aligned=len(times)==len(bids)
            obs=(d.trial_type=='Target').astype(int).to_list()
            meta=dict(dataset=k,scope=scope,subject=s,session=b,run=j)
            ct=dict(**meta,**schema,native=len(data),kept=len(times),derivative=len(bids),
                    optical_targets=sum(labels),derivative_targets=sum(obs),same_count=int(aligned),
                    equal_gaps=int(aligned and np.array_equal(np.diff(times),np.diff(bids))),
                    aligned_at_2000=int(aligned and np.array_equal(np.subtract(times,times[0])+2000,bids)),
                    same_labels=int(aligned and labels==obs),
                    optic_min=min(opt),optic_median=np.median(opt),optic_max=max(opt),
                    group_starts_increasing=int(np.all(np.diff([v[0]for v in data])>0)),
                    optic_increasing=int(np.all(np.diff(times)>0)))
            yield ct,data
    assert not allfiles

def units(base):
    logs=[];views=[];stats=[]
    for k in K:
        for report,data in read(base,k):
            logs.append(report)
            for u in range(7):
                v,c=decode(data[NS*u:NS*(u+1)])
                meta={x:report[x]for x in ['dataset','scope','subject','session','run']}
                meta['unit']=u
                views.append(dict(**meta,**v))
                stats.append(dict(**meta,**c))
    return pd.DataFrame(logs),pd.DataFrame(stats),views

def comparison(rows):
    ref=defaultdict(list)
    for r in rows:
        if r['scope']=='ref':
            ref[r['dataset'],r['run'],r['unit']].append(r)
    levels={'group':('group',),'mask':('mask',),'target':('target',),'symbol':('symbol',),
             'mask_and_symbol':('mask','symbol'),'group_and_symbol':('group','symbol')}
    tests=[]
    for k in K:
        for source in K:
            for scope in ('ref','rep'):
                a=[r for r in rows if r['dataset']==k and r['scope']==scope]
                outcomes=defaultdict(Counter)
                people=defaultdict(set);denom=0
                for r in a:
                    q=[x for x in ref[source,r['run'],r['unit']]if k!=source or x['subject']!=r['subject']]
                    if not q:continue
                    denom+=1
                    for name,fields in levels.items():
                        key=lambda v:tuple(v[u]for u in fields)
                        candidates=Counter(key(v)for v in q)
                        z=outcomes[name]
                        z['any']+=int(key(r)in candidates)
                        z['modal']+=int(key(r)==min(candidates,key=lambda x:(-candidates[x],x)))
                        z['fixed']+=int(len(candidates)==1)
                        if key(r)in candidates:people[name].add(r['subject'])
                    # Count existence, not pair multiplicity. A single query can
                    # have both a matching and a different-symbol donor.
                    q0=[x for x in q if x['mask']==r['mask']]
                    cases={'same_mask_other_symbol':any(x['symbol']!=r['symbol']for x in q0),
                       'same_mask_other_target':any(x['target']!=r['target']for x in q0),
                       'same_target_other_mask':any(x['target']==r['target'] and x['mask']!=r['mask']for x in q)}
                    for name,hit in cases.items():
                        outcomes[name]['any']+=int(hit)
                        if hit:people[name].add(r['subject'])
                for name,z in outcomes.items():
                    tests.append(dict(query=k,scope=scope,reference=source,view=name,n=len(a),available=denom,
                         hit=z['any'],people=len(people[name]),modal=z.get('modal'),fixed=z.get('fixed')))
    return tests

def summarize(logs,d,v):
    clock=[];units=[];word=[]
    for (k,scope),w in logs.groupby(['dataset','scope']):
        a=d[(d.dataset==k)&(d.scope==scope)]
        m=dict(dataset=k,scope=scope,people=w.subject.nunique(),runs=len(w))
        clock.append(dict(**m,**{j:int(w[j].sum())for j in ('repeated_index','sequential_index','tick_reversal','native','kept','derivative','same_count','equal_gaps',
              'aligned_at_2000','same_labels','optic_increasing','group_starts_increasing','optical_targets','derivative_targets')},
              optic_min=w.optic_min.min(),median_run_lag=w.optic_median.median(),optic_max=w.optic_max.max()))
        units.append(dict(**m,characters=len(a),**{j:int(a[j].sum())for j in (
              'full','groups','target_hits','marker_multiple','ratios','consistent','identified','complete_optical',
              'absent','feedback','mix1_equal','sorted_ids')},distinct_per_unit_min=a.distinct_symbols.min(),
              distinct_per_unit_max=a.distinct_symbols.max(),ids_min=a['size'].min(),ids_max=a['size'].max(),
              mix1_min=a.mix1_size.min(),mix1_max=a.mix1_size.max()))
        q=[r for r in v if r['dataset']==k and r['scope']==scope]
        for name in COLS:
            z=defaultdict(list);session=defaultdict(list)
            for r in q:
                z[r['subject'],r['run'],r['unit']].append(r[name])
                session[r['subject'],r['session']].append((r['run'],r['unit'],r[name]))
            words=Counter(tuple(w for j,u,w in sorted(l))for l in session.values())
            word.append(dict(**m,view=name,distinct=len(set(r[name]for r in q)),sessions=len(session),
                session_words=len(words),largest_session_word=max(words.values()),
                recurrent=sum(len(p)>=2 for p in z.values()),same_every_time=sum(len(p)>=2 and len(set(p))==1 for p in z.values())))
    return dict(native_clock=clock,native_units=units,native_overlap=comparison(v),native_words=word)

def main(base):
    logs,d,v=units(base)
    dest=base/'s282native';dest.mkdir(parents=True,exist_ok=True)
    logs.to_csv(dest/'runs.csv',index=False)
    d.to_csv(dest/'units.csv',index=False)
    (dest/'designs.json').write_text(json.dumps(v,separators=(',',':')))
    write_tables(ROOT/'results/S282',summarize(logs,d,v))

if __name__=='__main__':main(Path(sys.argv[1]))
