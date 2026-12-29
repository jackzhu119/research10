"""S600. Score actual early ties and prove final performance unaffected."""
from fractions import Fraction
import numpy as np
import pandas as pd
from guard_score import fits,read,keys,truths,BASE,ROOT,tab,assess
from speller_blind import JOBS,OUT,OB,name
from openbmi_table import codebook,instruction,ITEMS
from official_priority import DEST
from tie_audit import audit,credits,sufficient


def lee():
    a=codebook()
    y=instruction('test')
    packs={}
    full=[]
    for p,v in JOBS:
        k=name(OB,p,v,'test')
        with np.load(OUT/k)as z,np.load(DEST/'replay'/k)as ref:
            end=ref['5']
            full.append(dict(visit=v,n=len(y),correct=np.sum(end==y)))
            if p<=2:continue
            for seq in range(1,6):
                take=slice(12*seq)
                for h in ['shrink32','oas4']:
                    for method,s in [('eeg',z[h]),('joint',z[h]+z['personal'])]:
                        values=s[:,take]@a[take]
                        w=values==values.max(1,keepdims=True)
                        assert np.array_equal(w,values>=values.max(1,keepdims=True)-1.e-10)
                        if h=='shrink32'and method=='eeg':np.testing.assert_array_equal(ref[str(seq)],w.argmax(1))
                        packs.setdefault((h,method,seq),[]).append((p,v,w))
    rep=pd.DataFrame(full).groupby('visit').sum()
    verify=pd.read_csv(ROOT/'results/S585/table4.csv')
    np.testing.assert_array_equal(rep.correct,verify.replay_correct)
    np.testing.assert_array_equal(rep.n,verify.commands)
    summary=[];by_group=[];hist=[];personal=[];outcomes={}
    for (head,method,seq),records in packs.items():
        val=np.vstack([a for p,v,a in records])
        target=np.tile(y,len(records))
        stats=audit(val,target)
        dist=stats.pop('distribution_fixed')
        assert dist is not None and val.sum(1).max()<=2
        assert (seq==1)==(stats['tied']>0)
        people=np.repeat([p for p,v,w in records],len(y))
        visits=np.repeat([v for p,v,w in records],len(y))
        unit=pd.DataFrame(dict(p=people,v=visits,**credits(val,target)))
        outcomes[head,method,seq]=unit
        assert np.max(abs(unit['first']+unit['last']-2*unit.fractional))==0
        n=stats['commands']
        first=round(stats['first']*n)
        assert first==int(unit['first'].sum())
        hdr=dict(head=head,method=method,seq=seq)
        c,r=sufficient(val,target)
        for group in sorted({k for k,j in r},key=min):
            i,j=sorted(group)
            by_group.append(dict(**hdr,low=ITEMS[i],high=ITEMS[j],low_wins=r[group,i],
                high_wins=r[group,j],shift_half=(r[group,i]-r[group,j])/2))
        orders=sum(dist.values())
        moment=sum(Fraction(z*b,orders)for z,b in dist.items())
        var=sum(Fraction(b,orders)*(z-moment)**2 for z,b in dist.items())
        assert moment==Fraction(stats['expected_correct'])and var==Fraction(stats['variance_shared_correct'])
        for z,b in dist.items():
            hist.append(dict(**hdr,correct=z,accuracy=z/n,weight=b,denominator=orders))
        summary.append(dict(**hdr,people=len(set(people)),**stats,constant_correct=c,orientations=orders,
            independent_sd=float(Fraction(stats['variance_independent_correct']))**.5/n,shared_sd=float(var)**.5/n,
            exact_tail_first=sum(b for z,b in dist.items()if z>=first)/orders))
        for v0,g in [(0,unit),*unit.groupby('v')]:
            m=g.groupby('p').mean(numeric_only=True)
            for u,b in [('first','fractional'),('last','fractional'),('first','last')]:
                personal.append(dict(**hdr,visit=v0,policy=u,ref=b,a=m[u].mean(),b=m[b].mean(),
                            primary=int(head=='shrink32'and method=='eeg'and seq==1 and
                                    v0==0 and u=='first'and b=='fractional'),**assess(m[u]-m[b],600)))
    effects=[]
    for h in ['shrink32','oas4']:
        for seq in range(1,6):
            for order in ['first','last','fractional']:
                delta=(outcomes[h,'joint',seq][order]-outcomes[h,'eeg',seq][order]).to_numpy().reshape(52,2,36)
                effects.append(dict(head=h,seq=seq,policy=order,**assess(delta.mean((1,2)),600)))
    tab(600,'policy_effect',personal);tab(600,'shift_contrast',effects)
    tab(600,'priority',hist);tab(600,'summary',summary);tab(600,'winners',by_group)
    key=pd.DataFrame(summary)
    print(key[key.seq==1][['head','method','tied','winning_target_tied','first','fractional',
          'last','min_fixed_correct','max_fixed_correct','shared_sd','independent_sd']].round(5).to_string(index=False))
    primary,=[r for r in personal if r['primary']]
    print(primary)
    for r in outcomes.values():
        assert len(r)==3744


def transfer():
    labels=keys();rows=[]
    for q in fits().itertuples():
        if q.panel=='Lee':continue
        r=read(q)
        y=truths(q,labels)
        for b in ['first','full']:
            values=r[b][0]
            w=values==values.max(1,keepdims=True)
            assert np.array_equal(w,values>=values.max(1,keepdims=True)-1.e-10)
            accuracy=credits(w,y)
            rows.append(dict(panel=q.panel,budget=b,person=q.person,n=len(y),ties=int((w.sum(1)>1).sum()),
                        **{k:v.sum()for k,v in accuracy.items()}))
    d=pd.DataFrame(rows)
    out=d.groupby(['panel','budget']).agg(people=('person','nunique'),commands=('n','sum'),ties=('ties','sum'),
              first_index_correct=('first','sum'),last_index_correct=('last','sum'),
              fractional_correct=('fractional','sum')).reset_index()
    assert out.commands.sum()==2*1574
    tab(600,'external',out)
    print('external ties',out.ties.sum())


if __name__=='__main__':
    lee()
    transfer()
