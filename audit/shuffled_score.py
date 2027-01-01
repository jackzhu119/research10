"""S742 unseal the anonymous proposed folds against independent marker ledgers.
Original sample interval contact excludes any additional filtering support.
"""
import pandas as pd,numpy as np
from scipy.stats import binomtest
from shuffled_groups import (BASE,ROOT,STUDIES,bn,fr,sources,check_inputs,seal,permutation,
                             path,digest,save,tab)
from waveform_groups import plan,cut
from temporal_folds import contact
from rest_compare import holm

OUT=BASE/'s742readout'
ARMS=('lag','sync','unstructured','recorded')


def original(g,file):
    with np.load(file)as z:
        t=z['tick'].astype(int)
        if g in bn.SETS:
            r=np.unique(z['run'],return_inverse=True)[1].ravel();width=int(z['width'])
            size=int(z['R'])*int(z['n'])
            assert not len(t)%size
            group=np.arange(len(t))//size
        else:
            group=z['block'].astype(int)
            r=np.zeros(len(t),int);width=fr.WIDTH
        assert group.shape==r.shape==t.shape
        assert all(np.all(np.diff(t[r==u])>0)for u in np.unique(r))
        return r,t,width,group


def sweep(r,t,f,width):
    hit=np.zeros(len(r),int)
    for k in np.unique(r):
        b=np.flatnonzero(r==k)
        assert (np.diff(t[b])>0).all()
        for j in range(1,len(b)):
            l=b[:-j];h=b[j:]
            m=t[h]-t[l]<width
            if not m.any():break
            m&=f[l]!=f[h]
            hit[l[m]]+=1;hit[h[m]]+=1
    return hit


def table(source,group):
    _,a=np.unique(source,return_inverse=True)
    _,b=np.unique(group,return_inverse=True)
    count=np.zeros((a.max()+1,b.max()+1),int)
    np.add.at(count,(a,b),1)
    assert count.sum()==len(source)
    return count


def evaluate(j,entry,read=original,shuffle=permutation,location=path,output=OUT):
    g,file,i,s=entry
    r,t,width,y=read(g,file)
    n=len(y);k=len(np.unique(y))
    idx=shuffle(j,n)
    with np.load(location(j))as f:q=dict(f)
    assert q['count']==k
    out=[];details={}
    for h in ARMS:
        gap=np.nan
        if h in ('lag','sync'):
            a=q[h+'_group'];z=q[h+'_fold']
            ed=q[h+'_edges'];score=q[h+'_weight']
            np.testing.assert_array_equal(cut(ed,k),a)
            np.testing.assert_array_equal(plan(a,5),z)
            gap=score[n-k-1]-score[n-k]
        elif h=='unstructured':
            z=np.arange(n)%5
            a=np.arange(n)
        else:a=y[idx];z=plan(a,5)
        fold=np.empty(n,int);fold[idx]=z
        group=np.empty(n,int);group[idx]=a
        b=table(y,group);m=b>0
        fragmented=m.sum(1)>1
        mixed=m.sum(0)>1
        touched=m[:,mixed].any(1)
        pure=int((~fragmented&~touched).sum())
        good=int(pure==k)
        if h in ('lag','sync'):
            # If exactly recovered, the maximal inter-unit edge is exactly
            # the next MST join. The retained joins provide within-unit paths.
            a1=y[idx][ed]
            same=a1[:,0]==a1[:,1]
            assert good==int(same[:n-k].all()and not same[n-k:].any())
        strict=int(good==1 and gap>0)
        F=table(y,fold)
        exposed=(F>0).sum(1)>1
        contact_count,links=contact(r,t,fold,width)
        np.testing.assert_array_equal(contact_count,sweep(r,t,fold,width))
        assert (F.sum(0)>0).all()and F.shape==(k,5)
        details[h+'_fold']=fold
        out.append(dict(panel=g,person=i,record=s,method=h,primary=int(fr.main_cohort(g,i)if g in fr.SETS else 1),
                 recordings=1,epochs=n,units=k,exact=good,strict=strict,pure=pure,
                 fragmented=int(fragmented.sum()),merged_units=int(touched.sum()),mix_groups=int(mixed.sum()),
                 cut_units=int(exposed.sum()),cut_epochs=F[exposed].sum(),raw_pairs=links,
                 overlap_epochs=int((contact_count>0).sum()),clean=int(not links and not exposed.any()),
                 min_rows=np.bincount(fold).min(),max_rows=np.bincount(fold).max(),gap=gap))
    save(output/f'mapping_{j:03}.npz',truth=y,shuffle=idx,**details)
    return out


def evidence(a,g,seed=742):
    v=a[a.panel==g]
    b=v.groupby(['person','method']).exact.mean().unstack()
    d=(b.lag-b.sync).to_numpy();n=len(d)
    w=int((d>0).sum());l=int((d<0).sum())
    p=binomtest(w,w+l).pvalue if w+l else 1.
    lo,hi=np.quantile(np.random.default_rng(seed).choice(d,(20000,n)).mean(1),[.025,.975])
    return dict(panel=g,n=n,records=len(v)//len(ARMS),proposed=b.lag.mean(),control=b.sync.mean(),
                mean=d.mean(),lo=lo,hi=hi,positive=w,negative=l,ties=n-w-l,p=p)


def main():
    assert seal()==pd.read_csv(ROOT/'results/S742/seal.csv').to_dict('records')
    check_inputs()
    df=pd.DataFrame([r for j,t in enumerate(sources())for r in evaluate(j,t)])
    assert len(df)==151*4
    df.to_csv(OUT/'records.csv',index=False)
    t=df[df.primary==1];assert len(t)==149*4
    main=[evidence(t,g)for g in STUDIES]
    for a,p in zip(main,holm([v['p']for v in main])):a['holm']=p
    tab(742,'primary',main)
    cols=list(df.loc[:,'recordings':'clean'].columns)
    assert cols[0]=='recordings' and cols[-1]=='clean'
    groups=[]
    for g in [*STUDIES,'dry_all']:
        rows=df[df.panel=='dry']if g=='dry_all'else t[t.panel==g]
        for h in ARMS:
            a=rows[rows.method==h]
            v=a[a.exact==1].gap
            groups.append(dict(panel=g,method=h,people=a.person.nunique(),**a[cols].sum().to_dict(),
                               smallest_fold=a.min_rows.min(),largest_fold=a.max_rows.max(),
                               min_gap_on_exact=v.min()if len(v)and h in ('lag','sync')else np.nan))
    tab(742,'validation',groups)
    tab(742,'readout',[digest(list(OUT.glob('*')))])
    print(pd.DataFrame(main).to_string(index=False))
    print(pd.DataFrame(groups).query("method=='lag'").to_string(index=False))


if __name__=='__main__':main()
