"""S389. Repeated transcript controls. Never train a waveform model on test labels."""
from collections import Counter,defaultdict
import json
import numpy as np
import pandas as pd
from external_readout import OUT as FOLDER, BNCI,TU
from first_order import BASE,tab


def hit(pool,y):
    if not pool:return np.nan
    c=Counter(pool)
    correct=c[y]==max(c.values())
    return float(correct)/sum(q==max(c.values())for q in c.values())


def record(tag,d):
    transcript={person:tuple(zip(z.number,z.y))for person,z in d.groupby('person')}
    people=sorted(transcript)
    k=int(d.k.iloc[0])
    labels=defaultdict(list)
    for p,s,i,y in d[['person','sequence','number','y']].itertuples(index=False):
        labels[p].append((s,i,y))
    out=[]
    for person in people:
        for policy in ['other_people','different_transcript']:
            allowed=[p for p in people if p!=person and (policy=='other_people' or transcript[p]!=transcript[person])]
            ref=[w for p in allowed for w in labels[p]]
            hist=[v[2]for v in ref]
            by_seq=defaultdict(list);by_number=defaultdict(list);both=defaultdict(list)
            for s,i,y in ref:
                by_seq[s].append(y)
                by_number[i].append(y)
                both[i,s].append(y)
            for s,i,y in labels[person]:
                for feature,a in [('schedule',by_seq[s]),('ordinal',by_number[i]),('joint',both[i,s])]:
                    q=hit(a,y)
                    out.append(dict(tag=tag,policy=policy,person=person,number=i,feature=feature,
                              reference_people=len(allowed),n_ref=len(a),supported=len(a)>0,
                              alternatives=len(set(a)),hits=q,uniform=q if a else 1/k,
                              prior=q if a else hit(hist,y) if hist else 1/k))
    data=pd.DataFrame(out)
    groups=[]
    for (policy,feature),z in data.groupby(['policy','feature']):
        q=z.groupby('person')
        groups.append(dict(tag=tag,policy=policy,feature=feature,people=len(people),
            distinct_transcripts=len(set(transcript.values())),rows=len(z),
            reference_available=int((z.reference_people>0).sum()),covered=int(z.supported.sum()),
            unambiguous=int((z.alternatives==1).sum()),conditional_hits=z.hits.sum(),covered_accuracy=z.hits.mean(),
            uniform_fallback=q.uniform.mean().mean(),prior_fallback=q.prior.mean().mean()))
    entropies=[]
    # Empirical entropies are descriptive in-sample partitions; no unseen-label inference.
    def cond(labels):
        v=0
        for _,z in d.groupby(labels):
            p=z.y.value_counts().to_numpy()/len(z)
            v+=-np.dot(p,np.log2(p))*len(z)
        return v/len(d)
    entropies.append(dict(tag=tag,blocks=len(d),persons=len(people),H_given_order=cond('sequence'),
             H_given_ordinal=cond('number'),H_given_both=cond(['number','sequence']),
             ordinal_classes=d.number.nunique(),repeated_orders=d.sequence.value_counts().gt(1).sum(),
             ambiguous_repeats=d.groupby('sequence').y.nunique().gt(1).sum()))
    return groups,entropies



def adjust(a):
    x=np.array(a);order=x.argsort()
    s=np.minimum(1,np.maximum.accumulate(x[order]*np.arange(len(x),0,-1)))
    return s[order.argsort()]


def run():
    from first_order import ROOT
    z=pd.read_csv(ROOT/'results/S386/accuracy.csv')
    q=z[z.model.isin(['first','first_axis','order','ordinal','same_script'])].copy()
    q['holm_all']=adjust(q.shift_p)
    assert len(q)==45
    tab(389,'multiplicity',q.to_dict('records'))
    groups=[];ambiguity=[]
    for tag in BNCI+TU:
        d=pd.read_csv(FOLDER/(tag+'.csv'))
        d=d[d.model=='first'].sort_values(['person','number'])
        assert not d.duplicated(['person','number']).any()
        gg,e=record(tag,d)
        groups.extend(gg);ambiguity.extend(e)
    tab(389,'reference',groups)
    tab(389,'ambiguity',ambiguity)
    print(q[q.holm_all<=.05][['tag','model','lift','holm_all']].round(4).to_string(index=False))


def huebner():
    """Ordinal is local to a 7-character run. Also hold out all copies of its vector.
    Within-dataset reference always excludes the current person across sessions.
    Cross-study is an ID-space check, not evidence of shared semantic meaning.
    """
    raw=json.loads((BASE/'s282native/designs.json').read_bytes())
    k=42
    rows=[]
    d=pd.DataFrame(raw)
    d['seq']=d['mask'].apply(tuple)
    assert d.seq.map(len).eq(68).all()and d.symbol.between(1,k).all()
    words=d.sort_values('unit').groupby(['dataset','subject','session','run']).symbol.apply(tuple)
    assert words.map(len).eq(7).all()
    for r in d.itertuples():
        assert tuple((a>>(r.symbol-1))&1 for a in r.seq)==tuple(r.target)
        w=words.loc[r.dataset,r.subject,r.session,r.run]
        rows.append((r.dataset,r.scope,r.subject,r.session,r.run,r.unit,w,r.seq,r.symbol))
    lookup=defaultdict(list)
    for g,scope,p,t,j,u,w,s,y in rows:
        if scope=='ref':lookup[g,j,u].append((p,t,w,s,y))
    out=[]
    for g,scope,p,t,j,u,w,s,y in rows:
        for h in sorted(d.dataset.unique()):
            other=[a for a in lookup[h,j,u]if h!=g or p!=a[0]]
            for policy,allowed in [('other_people',other),('different_word',[a for a in other if a[2]!=w])]:
                base=[a[4]for a in allowed]
                exact=[a[4]for a in allowed if a[3]==s]
                out.append(dict(query=g,source=h,scope=scope,policy=policy,person=p,word=w,
                        potential=int(bool(other)),available=int(bool(base)),covered=int(bool(exact)),
                        identical_label=int(y in exact),different_label=int(any(a!=y for a in exact)),
                        ambiguous=int(len(set(exact))>1),hit_given_order=hit(exact,y),hit_given_ordinal=hit(base,y),
                        hit_no_order_on_overlap=hit(base,y) if exact else np.nan,
                        hit_with_fallback=hit(exact or base,y) if base else 1/k))
    data=pd.DataFrame(out)
    acc=[]
    for (g,h,scope,policy),z in data.groupby(['query','source','scope','policy']):
        acc.append(dict(query=g,source=h,scope=scope,policy=policy,people=z.person.nunique(),words=z.word.nunique(),
              blocks=len(z),**z[['potential','available','covered','identical_label','different_label','ambiguous']].sum().to_dict(),
              **z[['hit_given_order','hit_given_ordinal','hit_no_order_on_overlap','hit_with_fallback']].mean().to_dict()))
    tab(389,'huebner',acc)
    print(pd.DataFrame(acc).query("scope=='rep'")[['query','source','policy','blocks','available','covered','different_label','hit_given_order']].round(4).to_string(index=False))


if __name__=='__main__':
    run()
    huebner()
