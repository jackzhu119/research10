"""S515. Check archive dependence using full event index signatures, not titles."""
from collections import Counter
import numpy as np
import pandas as pd
from first_order import BASE,tab
from clinical_sources import META
from hashlib import sha256


def signature(v):
    return sha256(np.asarray(v,dtype='<i8').tobytes()).hexdigest()


def census(k):
    home=BASE/'s483source' if k in ('nm000262','nm001791')else META
    r=[]
    for p in sorted((home/k).rglob('*events.tsv')):
        d=pd.read_csv(p,sep='\t')
        sample=np.rint(d.onset*500).astype(int)if 'sample'not in d else d['sample'].to_numpy()
        if k=='nm001810':v=d.trial_type.str.replace('stim_','',regex=False).astype(int).to_numpy()
        else:v=d.value.to_numpy()
        group='all'
        if k=='on003190':
            ok=(v>=1)&(v<=9)
            lookup=(v>=101)&(v<=109)
            idx=np.maximum.accumulate(np.where(lookup,np.arange(len(d)),-1))
            start=np.maximum.accumulate(np.where(v==201,np.arange(len(d)),-1))
            labs=np.where((idx[ok]>=0)&(idx[ok]>=start[ok]),v[ok]==v[idx[ok]]-100,-1)
            group=p.name.split('task-')[1].split('_')[0]
        elif k=='nm000262':
            ok=(v>=1)&(v<=2)
            labs=(v[ok]==2)
        else:
            ok=(v==33285)|(v==33286)
            labs=v[ok]==33285
        a=sample[ok]
        assert len(a)>0
        known=labs>=0
        check_both=signature(np.r_[np.diff(a[known]),labs[known]])if known.any()else ''
        r.append(dict(verify_only=check_both,dataset=k,group=group,n=len(a),unverified=(labs<0).sum(),clock=signature(np.diff(a)),
                labels=signature(labs),both=signature(np.r_[np.diff(a),labs])))
    return pd.DataFrame(r)


def run():
    summary=[]
    for s,t in [('on003190','nm000262'),('nm001810','nm001791')]:
        a=census(s);b=census(t)
        for name,x in a.groupby('group'):
            r=dict(candidate=s,group=name,previous=t,files=len(x),prior_files=len(b),
                flashes=x.n.sum(),prior_flashes=b.n.sum(),unverified_roles=x.unverified.sum())
            for k in ['clock','labels','both']:
                r[k+'_intersect']=sum((Counter(x[k])&Counter(b[k])).values())
                r[k+'_covered']=x[k].isin(b[k]).sum()
            r['registered_subset']=sum((Counter(x.verify_only)&Counter(b.both)).values())
            summary.append(r)
    tab(515,'dependence',summary);print(pd.DataFrame(summary).to_string(index=False))


if __name__=='__main__':run()
