"""S538. External pre-outcome forecasts from Zheng et al. (2020) marker times."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from zheng_source import manifest,META,ids
from pair_exclusion import overlap,forecast
from centroid_null import gram,kernel,weights,exact_credit
from typing_packets import digest
from rotation_decomposition import save

OUT=BASE/'s538out'
EDGES=np.arange(-200,601,50)


def inputs():
    rows=[]
    for j,r in enumerate(manifest()):
        p,s,run=ids(r)
        table=pd.read_csv(META/r['file'].replace('_eeg.bdf','_events.tsv'),sep='\t')
        assert len(table)==1400
        t=table['sample'].to_numpy().reshape(14,100)
        y=(table['value'].to_numpy()==2).reshape(14,100)
        assert np.all(np.diff(t.ravel())>0)and np.all(y.sum(1)==4)
        np.testing.assert_array_equal(y.ravel(),table.trial_type.to_numpy()=='Target')
        assert np.min(t[1:,0]-t[:-1,-1])>=1000
        part=np.random.default_rng([538,j,0]).integers(5,size=t.shape)
        block=np.random.default_rng([538,j,1]).integers(5,size=(len(t),1))
        purged=[]
        for v,b in zip(t,part):
            full=overlap(v,799)
            purged.append(np.stack([(b!=h)&~(full@(b==h))for h in range(5)],1))
        save(OUT/'keys'/f'{j:03d}.npz',tick=t,y=y,part=part,block=np.broadcast_to(block,t.shape),
             purged=np.stack(purged))
        rows.append(dict(file=j,person=p,dyad=(p+1)//2,session=s,run=run))
    d=pd.DataFrame(rows)
    d.to_csv(OUT/'files.csv',index=False)
    return d


def check():
    seal=digest(list((OUT/'keys').glob('*.npz'))+[OUT/'files.csv'])
    assert pd.read_csv(ROOT/'results/S538/seal.csv').iloc[0].to_dict()==seal
    return pd.read_csv(OUT/'files.csv')


def load(files):
    x=[]
    for j in files:
        with np.load(OUT/'keys'/f'{j:03d}.npz')as a:x.append(dict(a))
    return {k:np.concatenate([q[k]for q in x])for k in x[0]}


def centroid(G,y,part,block,purged):
    # G depends on each stream's exact irregular onsets.
    result=[]
    for name,f in [('event',part),('component',block),('purged',part)]:
        hits=0.;pairs=0
        for h in np.unique(f):
            held=f==h
            train=~held if name!='purged'else purged[:,:,h]
            w=weights(y,train)
            v=np.einsum('bi,bij->bj',w,G)
            var=(v*w).sum()
            assert var>0
            b,i,j=np.nonzero((y&held)[:,:,None]&(~y&held)[:,None,:])
            sig=G[b,i,i]+G[b,j,j]-2*G[b,i,j]
            assert (sig>0).all()
            corr=(v[b,i]-v[b,j])/np.sqrt(var*sig)
            hits+=exact_credit(corr,61).sum()
            pairs+=len(corr)
        result.append(dict(mode=name,auc=hits/pairs,pairs=pairs))
    return result


def person(job):
    p,files=job
    d=load(files);t=d.pop('tick')
    label=d['y']
    meta=dict(person=p,dyad=(p+1)//2)
    rows=[]
    for j,(a,y)in enumerate(zip(t,label)):
        primary=forecast(y,overlap(a,796))
        raw=overlap(a,799);official=overlap(a,999)
        pat=''.join('1'if k else '0'for k in y)
        rows.append(dict(**meta,stream=j,pattern=pat,**primary,physical=int(raw.sum()//2),
              raw_keep=np.mean(.8**raw.sum(1)),official_edges=int(official.sum()//2),
              official_keep=np.mean(.8**official.sum(1)),actual_keep=d['purged'][j].sum()/400))
    law=[]
    for base in (True,False):
        K=kernel(EDGES,base)
        G=np.stack([gram(q,K)for q in t])
        for item in centroid(G,**d):law.append(dict(**meta,feature='baseline'if base else 'post',**item))
    return rows,law


def run():
    panel=inputs()
    jobs=[(p,h.file.to_numpy())for p,h in panel.groupby('person')]
    labels=np.stack([load(v)['y']for _,v in jobs])
    assert np.array_equal(labels[::2],labels[1::2])
    groups=labels.reshape(14*6,1400)
    with ProcessPoolExecutor(3)as pool:
        a=list(pool.map(person,jobs))
    t=pd.DataFrame([v for x,_ in a for v in x])
    d=pd.DataFrame([v for _,x in a for v in x])
    t.to_csv(OUT/'forecast.csv.gz',index=False);d.to_csv(OUT/'centroid.csv',index=False)
    cols=['direct','chain','keep','raw_keep','official_keep','actual_keep']
    means=[]
    for key,rows in [('dyad',t.groupby('dyad')[cols].mean()),('pattern',t.groupby('pattern')[cols].mean())]:
        means.append(dict(unit=key,units=len(rows),**rows.mean().to_dict()))
    tab(538,'opportunity',means)
    tab(538,'panel',[dict(records=len(panel),people=len(jobs),dyads=t.dyad.nunique(),
              distinct_record_labels=len(np.unique(groups,axis=0)),streams=len(t),events=len(t)*100,
              distinct_streams=t.pattern.nunique(),targets=int(labels.sum()),eligible=t.edges.sum(),
              physical=t.physical.sum(),nominal_protocol=t.official_edges.sum())])
    tab(538,'centroid',d.groupby(['mode','feature']).agg(people=('person','size'),dyads=('dyad','nunique'),
          pairs=('pairs','sum'),expected=('auc','mean')).reset_index())
    seal=digest(list((OUT/'keys').glob('*.npz'))+[OUT/'files.csv'])
    tab(538,'seal',[seal]);print(seal);print(pd.DataFrame(means).round(6).to_string(index=False))


if __name__=='__main__':run()
