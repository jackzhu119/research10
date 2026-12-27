"""S450. Exact longest shared within-field event strings; no editing of labels."""
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from terminal_views import STORE,FS
from marker_inference import read,metrics,folds_by_subject,direction,sufficient
from first_order import BASE,tab

OUT=BASE/'s450out'

def common(records):
    """Longest shared contiguous slice of tokens across distinct records.
    A suffix-array doubling construction with unique file delimiters.
    Labels/positions are not returned to evaluation code.
    """
    lengths=[len(r)for r in records]
    n=sum(lengths)
    if len(records)<2 or n==0:return 0
    u=np.concatenate(records).reshape(n,-1)
    _,w=np.unique(u,axis=0,return_inverse=True)
    seq=np.concatenate([np.r_[s+len(records),j]for j,s in enumerate(np.split(w.ravel(),np.cumsum(lengths)[:-1]))])
    owner=np.repeat(np.arange(len(records)),np.asarray(lengths)+1)
    rank=seq.copy();h=1;N=len(rank)
    while True:
        right=np.r_[rank[h:],np.full(h,-1)][:N]
        sa=np.lexsort((right,rank))
        changes=np.r_[0,(rank[sa][1:]!=rank[sa][:-1])|(right[sa][1:]!=right[sa][:-1])]
        rank[sa]=np.cumsum(changes)
        if rank[sa[-1]]==N-1:break
        h*=2
    best=0;match=0
    for j in range(N):
        r=rank[j]
        if r==0:match=0;continue
        k=sa[r-1]
        while j+match<N and k+match<N and seq[j+match]==seq[k+match]:
            match+=1
        if owner[j]!=owner[k]:best=max(best,match)
        if match:match-=1
    return int(best)

def aligned(a,b):
    n=min(len(a),len(b))
    same=np.all((a[:n]==b[:n]).reshape(n,-1),axis=1)
    bad=np.flatnonzero(~same)
    longest=np.diff(np.r_[-1,bad,n]).max()-1
    return (int(same.sum()),int(bad[0]if len(bad)else n),int(longest),
            int(len(a)==len(b)and not len(bad)))

def fields(z):
    d=z['rawlabel']
    t=z['raw']
    c=z['rawmask']
    M=z['labels']
    mask=z['clean']
    return {'flag':d,'mask':c,'flagged_event':d*12+c,'sample':t,'difference':np.diff(t),
            'voltage16':z['volts'],'pair_slots':M,'pair_ids':np.sort(mask[M].reshape(-1,2),axis=1),
            'group_order':mask,'group_ticks':z['ticks'],'group_relative':np.diff(z['ticks']),
            'group_status':M*12+mask}

def main():
    F=STORE/'bi2014'
    checks=pd.concat(pd.read_csv(f) for f in sorted(F.glob('??/checks.csv')))
    assert set(checks.person)==set(range(1,65))
    data={};raw={};eeg=[]
    for p in sorted(F.glob('??/*-00.npz')):
        with np.load(p)as f:q=dict(f)
        who=int(p.stem[:2])
        np.testing.assert_array_equal(q['raw'],q['rawcsv'])
        np.testing.assert_array_equal(q['rawlabel'],q['rawcsvstatus']==2)
        np.testing.assert_array_equal(q['rawlabel'],q['rawcsvcode']>=60)
        np.testing.assert_array_equal(q['rawmask'],np.where((q['rawcsvcode']//20)%2==1,0,6)+q['rawcsvcode']%20)
        raw[who]=q;data[who]=fields(q)
        eeg.append(q['eeg_sign'].item())
    assert len(set(eeg))==64
    stat=[]
    for scope,s in [('all',checks),('other',checks[~checks.person.isin([61,62])]),
                   ('audit_pair',checks[checks.person.isin([61,62])])]:
        stat.append(dict(scope=scope,people=len(s),maxrel=s.csvmaxrel.max(),unique_eeg=len(s),
                **s.drop(columns=['person','csvmaxrel']).sum().to_dict()))
    tab(450,'coverage',stat)
    agg=[];special=[];out=[]
    OUT.mkdir(exist_ok=True)
    for key in data[1]:
        sequences=[data[i][key]for i in sorted(data)]
        rows=[]
        for i,j in combinations(range(1,65),2):
            a,b=data[i][key],data[j][key]
            n=min(len(a),len(b))
            h,prefix,best,exact=aligned(a,b)
            rows.append(dict(i=i,j=j,aligned=n,equal=h,prefix=prefix,longest=best,exact=exact))
        f=pd.DataFrame(rows)
        f.to_csv(OUT/(key+'.csv.gz'),index=False)
        paired=f[(f.i==61)&(f.j==62)]
        for scope,s,records in [('all',f,sequences),('other',f[(~f.i.isin([61,62]))&(~f.j.isin([61,62]))],
                              [data[i][key]for i in sorted(data) if i not in (61,62)]),
                              ('audit_pair',paired,[data[61][key],data[62][key]])]:
            agg.append(dict(field=key,sample=scope,pairs=len(s),shared_full=s.exact.sum(),
                   prefix=s.prefix.max(),aligned_run=s.longest.max(),any_offset=common(records),
                   aligned=s.aligned.sum(),same=s.equal.sum()))
    tab(450,'strings',agg)
    r,m,z=read('bi2014')
    people=m.person.to_numpy();tr=~np.isin(people,[1,61,62])
    # One common orientation, no outcome-dependent refitting. Out-of-fold in the reference.
    F=folds_by_subject(people[tr])
    cache=[sufficient(z['post'][tr][F==j],z['labels'][tr][F==j])for j in range(5)]
    y=z['labels'];w=direction(cache)
    post=z['post']@w
    for k in range(5):
        ix=np.flatnonzero(tr)[F==k]
        post[ix]=z['post'][ix]@direction([a for j,a in enumerate(cache)if j!=k])
    A=metrics(post,y)['auc']
    for i in sorted(data):
        item=raw[i]
        p=y[people==i]
        np.testing.assert_array_equal(p,item['labels'][item['ordinal']])
        L=item['labels'][:,:11]
        v=np.diff(item['ticks'])
        q=fields(item)['pair_ids']
        both=np.all(np.diff(q,axis=0)==0,axis=1)
        out.append(dict(subject=i,groups=len(L),ERP=A[people==i].mean(),gap=1000/FS*(v[L].mean()-v[~L].mean()),
                   steps=len(both),persistent=both.sum(),distinct=len(np.unique(q,axis=0))))
    a=pd.DataFrame(out)
    a.to_csv(OUT/'context.csv',index=False)
    for name,group in [('reference',a[~a.subject.isin([1,61,62])]),('audit_pair',a[a.subject.isin([61,62])])]:
        special.append(dict(sample=name,people=len(group),ERP_min=group.ERP.min(),ERP_max=group.ERP.max(),gap_min=group.gap.min(),gap_max=group.gap.max(),**group.drop(columns='subject').mean().to_dict()))
    tab(450,'context',special)
    print(pd.DataFrame(agg).query("field in ('flag','mask','voltage16','pair_ids','pair_slots')")[
                 ['field','sample','shared_full','prefix','any_offset']].to_string(index=False))
    print(pd.DataFrame(special).round(4).to_string(index=False))

if __name__=='__main__':main()
