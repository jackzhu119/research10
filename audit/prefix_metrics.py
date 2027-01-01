"""S782/783. Endpoint, ranking and missing-prefix checks, with people as units."""
from itertools import combinations
import warnings
import numpy as np,pandas as pd
from layout_readout import paired,correct
from prefix_replay import READ,ROOT,digest,tab


def individuals(v):
    groups=['panel','person','head','prior']
    w=v.copy();w['credit']=w.symbol*w.n;w['aligned']=w.match*w.n
    w['displaced']=w.sham_symbol*w.n
    for h in ['credit','aligned','displaced','useful','after']:w[h]=w[h].astype(float)
    w=w.groupby(groups,as_index=False).agg(
        files=('file','size'),commands=('n','sum'),credit=('credit','sum'),prefix=('prefix','mean'),
        file_credit=('full','mean'),useful=('useful','sum'),after=('after','sum'),aligned=('aligned','sum'),
        shuffled=('sham_file','mean'),displaced=('displaced','sum'))
    w['symbol']=w.credit/w.commands;w['match']=w.aligned/w.commands
    w['shuffled_symbol']=w.displaced/w.commands
    w['before_failure']=w.useful/w.commands
    w['downstream']=w.after/w.commands
    w.loc[w['head'].isin(['prior','device']),'shuffled_symbol']=np.nan
    np.testing.assert_allclose(w.before_failure+w.downstream,w.symbol,atol=1.e-12,rtol=0)
    cols=['files','commands','symbol','file_credit','prefix','match','before_failure','downstream','shuffled','shuffled_symbol']
    add=[]
    for h in ['joint','prior']:
        a=w[w['head']==h].groupby(['panel','person'])[cols].mean().reset_index()
        a['head']=h;a['prior']='equal_24';add.append(a)
    return pd.concat([w[groups+cols]]+add,ignore_index=True)


def top(z):
    # The incoming index puts the EEG-only control first and other names alphabetically.
    return z.index[np.flatnonzero(z.to_numpy()>=z.max()-1.e-12)[0]]


def ranks(x):
    a,b=x.symbol.to_numpy(),x.file_credit.to_numpy()
    edges=np.triu_indices(len(x),1)
    m=(a[:,None]-a)[edges];n=(b[:,None]-b)[edges]
    keep=(abs(m)>1.e-12)&(abs(n)>1.e-12)
    flips=int(((m*n<0)&keep).sum())
    return dict(pairs=len(m),both_strict=keep.sum(),reverse=flips)


def rank_selection(v):
    out=[];rows=[]
    for g,d in v.groupby('panel'):
        a=d[d['head'].isin(['joint','neural'])&(d.prior!='equal_24')]
        prior=['uniform']+sorted(set(a.prior)-{'uniform'})
        assert len(prior)==25
        ids=sorted(a.person.unique())
        for f in [0,1]:
            tr=a[a.person.isin(ids[f::2])]
            te=a[a.person.isin(ids[1-f::2])]
            vals=['symbol','file_credit']
            x=tr.groupby('prior')[vals].mean().loc[prior]
            y=te.groupby('prior')[vals].mean().loc[prior]
            k=top(x.symbol);l=top(x.file_credit)
            out.append(dict(panel=g,fold=f,train=tr.person.nunique(),test=te.person.nunique(),
                  by_symbols=k,by_files=l,symbol_pick_symbol=y.loc[k,'symbol'],
                  symbol_pick_file=y.loc[k,'file_credit'],file_pick_symbol=y.loc[l,'symbol'],
                  file_pick_file=y.loc[l,'file_credit'],delta=y.loc[l,'file_credit']-y.loc[k,'file_credit']))
        x=a.groupby('prior')[['symbol','file_credit']].mean().loc[prior]
        rows.append(dict(panel=g,people=len(ids),best_symbol=top(x.symbol),best_file=top(x.file_credit),**ranks(x)))
    tab(782,'selection',out);tab(782,'rank',rows)
    return rows


def first(v):
    tests=[];summary=[];small=[]
    for label,b in [('complete',v),('six',v[v.n==6]),('canonical',v[v.canonical==1]),
            ('own_calibration',v[v.other_calibration==0]),('distinct_text',v)]:
        if label=='distinct_text':
            # Participant first, then equal weight for each numeric phrase. A
            # supplemental deployment estimand, not an extra primary analysis.
            keys=['panel','person','head','prior','phrase']
            agg=['n','symbol','prefix','full','useful','after','match','sham_file','sham_symbol']
            b=b.groupby(keys,as_index=False)[agg].mean();b['file']=np.arange(len(b))
        w=individuals(b)
        if label=='complete':rr=rank_selection(w)
        for (g,h,p),a in w.groupby(['panel','head','prior']):
            if label!='complete'and p not in ['uniform','equal_24','numeric_code','gpt2','ngram5']:continue
            u=dict(cohort=label,panel=g,head=h,prior=p,people=len(a),
                files=round(a.files.sum()),commands=round(a.commands.sum()))
            r=dict(**u,**a.iloc[:,6:].mean().to_dict())
            summary.append(r)
            if label=='complete' and p in ['equal_24','uniform','numeric_code']:small.append(r)
        if label!='complete':continue
        for g,t in w.groupby('panel'):
            neural=t[t['head']=='neural'].set_index('person').sort_index()
            mix=t[(t['head']=='joint')&(t.prior=='equal_24')].set_index('person').sort_index()
            assert neural.index.equals(mix.index)
            for left,right in [('symbol','symbol'),('file_credit','file_credit'),('file_credit','shuffled')]:
                ref=neural[right]if left==right else mix[right]
                d=mix[left]-ref
                tests.append(dict(panel=g,metric=left,comparison='neural'if left==right else 'packet',
                   commands=int(neural.commands.sum()),files=int(neural.files.sum()),estimate=mix[left].mean(),
                   baseline=ref.mean(),**paired(d,782)))
    assert len(tests)==12
    correct(tests)
    tab(782,'primary',tests);tab(782,'models',summary);tab(782,'levels',small)
    print(pd.DataFrame(tests)[['panel','metric','comparison','n','estimate','baseline','change','lo','hi','wins','losses','holm']].round(5).to_string(index=False))
    print(pd.DataFrame(rr).to_string(index=False))


def uncertainty(v):
    cols=['lower','upper','observed','fallback','teacher','neural']
    a=v.copy()
    a[cols]=a[cols].mul(a.n,axis=0)
    k=['panel','person','feedback','prior']
    q=a.groupby(k)[cols+['n','resolved','common','delta_count']].sum()
    q['files']=a.groupby(k).size()
    q[cols]=q[cols].div(q.n,axis=0)
    q['resolved_rate']=q.resolved/q.files
    q['common_rate']=q.common/q.n;q['moves']=q.delta_count/q.n
    q=q.drop(columns=['common','delta_count','resolved']).reset_index()
    mix=q.groupby(k[:-1],as_index=False).mean(numeric_only=True);mix['prior']='equal_24'
    q=pd.concat([q,mix],ignore_index=True)
    out=[]
    for (g,h,p),b in q.groupby(['panel','feedback','prior']):
        m=b.drop(columns=['n','files']).mean(numeric_only=True).to_dict()
        out.append(dict(panel=g,feedback=h,prior=p,people=len(b),files=int(b.files.sum()),
            commands=int(b.n.sum()),**m))
    tab(783,'coverage',out)
    t=pd.DataFrame(out);u=t[t.prior=='equal_24']
    q=[]
    for (g,k),d in t[t.prior!='equal_24'].groupby(['panel','feedback']):
        assert len(d)==24
        q.append(dict(panel=g,feedback=k,models=len(d),definitely_above=(d.lower>d.neural+1e-12).sum(),
                 definitely_below=(d.upper<d.neural-1e-12).sum(),teacher_above=(d.teacher>d.neural+1e-12).sum(),
                 neutral_above=(d.fallback>d.neural+1e-12).sum()))
    tab(783,'bounds',q);tab(783,'mixture',u.to_dict('records'))
    print(u[u.feedback=='self'][['panel','observed','teacher','lower','upper','fallback','neural']].round(4).to_string(index=False))


def main():
    fs=[READ/f for f in ('files.csv','uncertain.csv','released.csv')]
    assert digest(fs)==pd.read_csv(ROOT/'results/S782/readout.csv').iloc[0].to_dict()
    v,b,r=[pd.read_csv(f)for f in fs]
    assert v.file.nunique()==654 and v[v['head']=='neural'].n.sum()==3337
    first(v);uncertainty(b)
    out=[]
    for (g,p),t in r.groupby(['panel','prior']):
        out.append(dict(panel=g,prior=p,people=len(t),commands=t.commands.sum(),symbol=t.symbol.mean(),
                     numeric=t.logged.mean()))
    tab(782,'released',out)


if __name__=='__main__':main()
