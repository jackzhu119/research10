"""S282b. Declared run structure rather than file-order adjacency.

No waveform, clock or response is used to choose a match. Edit costs compare
labels after the fact and never correct a test input.
"""
from pathlib import Path
import sys,re
import numpy as np
import pandas as pd
from collections import Counter,defaultdict
from replay_orders import ROOT,orders,events,unpack,ATT,SPELL

def distance(a,b):
    """Myers (1999), unit Levenshtein distance using Python integer bit vectors."""
    if len(b)<len(a):a,b=b,a
    n=len(a)
    if not n:return len(b)
    marks=defaultdict(int)
    for i,x in enumerate(a):marks[x]|=1<<i
    p=(1<<n)-1;l=0;score=n
    mask=1<<(n-1)
    for x in b:
        m=marks[x]
        v=m|l
        h=(((m&p)+p)^p)|m
        hp=l|~(h|p);hm=p&h
        score+=int(bool(hp&mask))-int(bool(hm&mask))
        hp=(hp<<1)|1
        p=(hm<<1)|~(v|hp)
        l=hp&v
    return score

def loc(r):
    q=re.search(r'_ses-(\d+)_task-p300_run-(\d+)',r['file'])
    return int(q[1]),int(q[2])

def matrix(base,k):
    a=list(orders(base,k,'ref'));b=list(orders(base,k,'rep'))
    records=[];out=[]
    for scope,qry in [('ref',a),('rep',b)]:
        for r in qry:
            ses,j=loc(r);s=r['subject']
            for mode in ('earlier_same_run','ref_same_run','ref_other_run','earlier_other_run'):
                hist=[u for u in (qry if mode.startswith('earlier')else a)
                     if ((u['subject']==s and loc(u)[0]<ses) if mode.startswith('earlier') else u['subject']!=s)
                     and (loc(u)[1]==j)==('same_run'in mode)]
                if not hist:continue
                bank=set(u['word'] for u in hist)
                # If multiple candidates exist, disclose oracle selection as
                # distinct from the most frequent one available prospectively.
                counts=Counter(u['word'] for u in hist)
                top=min(bank,key=lambda v:(-counts[v],v))
                y=r['word'];n=len(y)
                common=distance(top,y)
                best=0 if y in bank else min(distance(x,y)for x in bank)
                records.append(dict(dataset=k,scope=scope,mode=mode,person=s,session=ses,run=j,distinct=len(bank),
                              exact=int(best==0),top_exact=int(common==0),edits=best,top_edits=common,
                              norm=best/n,top_norm=common/n,length=n))
    df=pd.DataFrame(records)
    for (scope,mode),w in df.groupby(['scope','mode']):
        people=w.groupby('person')
        out.append(dict(dataset=k,query=scope,pool=mode,people=w.person.nunique(),runs=len(w),
             any_exact=int(w.exact.sum()),top_exact=int(w.top_exact.sum()),people_exact=int(people.exact.max().sum()),
             people_all_top=int(people.top_exact.min().sum()),median_templates=w.distinct.median(),
             median_best=w.edits.median(),median_top=w.top_edits.median(),max_best=w.edits.max(),
             edits_best=int(w.edits.sum()),edits_top=int(w.top_edits.sum()),observations=int(w.length.sum()),
             mean_best_norm=people.norm.mean().mean(),mean_top_norm=people.top_norm.mean().mean()))
    return records,out

def dual(d):
    units=defaultdict(list)
    for _,u in d.groupby('sequencenumber',sort=False):
        assert len(u)==36 and u.stimnumber.astype(int).tolist()==list(range(36))
        assert u.condition.nunique()==u.streamnumber.nunique()==1
        units[u.streamnumber.iloc[0]].append(u)
    for w in units.values():
        if len(w)!=2:
            yield dict(copies=len(w),complete=0);continue
        a,b=w
        def same(col):
            return int(np.array_equal(a[col],b[col]))
        targets=['objecttarget','lettertarget']
        g=lambda v:np.round(np.diff(pd.to_numeric(v.onset)),6)
        yield dict(copies=len(w),complete=1,opposite=int(a.condition.iloc[0]!=b.condition.iloc[0]),
                object=same('objectstimnumber'),letter=same('letterstimnumber'),
                both=same(['objectstimnumber','letterstimnumber']),
                names=same(['objectstim','letterstim']),same_gaps=int(np.array_equal(g(a),g(b))),
                target_changes=int(np.any(a[targets].to_numpy()!=b[targets].to_numpy(),axis=1).sum()),
                two_back_change=int(np.count_nonzero(a.is2back.to_numpy()!=b.is2back.to_numpy())),
                n=len(a))

def multi(base):
    raw=[];out=[];neg=[]
    for k in sorted(ATT):
        for scope in ('ref','rep'):
            for p,b in events(base,k,scope):
                rows=list(dual(unpack(b)))
                for r in rows:raw.append(dict(dataset=k,scope=scope,person=p.split('/')[0],**r))
    for (k,scope),w in pd.DataFrame(raw).groupby(['dataset','scope']):
        g=w.groupby('person')
        out.append(dict(dataset=k,query=scope,people=w.person.nunique(),streams=len(w),
                 sequences=w.copies.sum(),perfect_people=int(g.both.min().eq(1).sum()),
                 **{f:int(w[f].sum())for f in (
                  'complete','opposite','object','letter','both','names','same_gaps','target_changes','two_back_change','n')}))
    basepool=[]
    for scope in ('ref','rep'):
        data=[]
        for p,b in events(base,'on004018',scope):
            for trial,u in unpack(b).groupby('trialnumber',sort=False):
                v=tuple(u.loc[u.istarget=='0','stimulusnumber'])
                assert len(set(v))>1
                data.append((p.split('/')[0],v))
        if scope=='ref':basepool=data
        for mode in ('within','ref','other'):
            people=Counter();runs=0
            pool=basepool if mode=='ref'else data
            g=defaultdict(Counter)
            for s,v in pool:g[v][s]+=1
            for s,v in data:
                same=g[v][s]
                hit=same>=2 if mode=='within'else len(g[v])>int(s in g[v])
                if hit:people[s]+=1;runs+=1
            neg.append(dict(dataset='on004018',query=scope,mode=mode,people=len({s for s,v in data}),
                 streams=len(data),distinct=len(g)if pool is data else len(set(v for s,v in data)),
                 matches=runs,hit_people=len(people),shortest=min(len(v)for s,v in data),
                 longest=max(len(v)for s,v in data)))
    return raw,out,neg

def main(base):
    pub=ROOT/'results/S282';out=base/'s282'
    data=[];stats=[]
    for k in ('nm000199','nm000195'):
        a,b=matrix(base,k)
        data+=a;stats+=b
    pd.DataFrame(data).to_csv(out/'matrix.csv',index=False)
    pd.DataFrame(stats).to_csv(pub/'matrix.csv',index=False)
    a,b,c=multi(base)
    pd.DataFrame(a).to_csv(out/'dual.csv',index=False)
    pd.DataFrame(b).to_csv(pub/'dual.csv',index=False)
    pd.DataFrame(c).to_csv(pub/'rsvp.csv',index=False)

if __name__=='__main__':main(Path(sys.argv[1]))
