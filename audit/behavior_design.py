"""Inspect complete trial tables, never imply missing original presentations."""
import rdata
import numpy as np
from behavior_source import *
def data(k,label):
    f=f'{k}_{PACK[k]}.tar.gz';file=DST/f
    pin=pd.read_csv(ROOT/'catalog/behavior_sources.csv').set_index('package')
    assert pin.loc[k,'sha256']==hashlib.sha256(file.read_bytes()).hexdigest()
    with tarfile.open(file)as t:
        content=t.extractfile(k+'/data/'+label+'.rda').read()
    x=rdata.read_rda(io.BytesIO(content),default_encoding="latin1")
    return x[label]
def docs(k,label):
    f=f'{k}_{PACK[k]}.tar.gz'
    with tarfile.open(DST/f)as t:
        doc=t.extractfile(k+'/man/'+label+'.Rd').read().decode('utf8',errors='replace')
    print(doc.split('\\examples')[0][:1800])
def scan():
    for k,labels in [('languageR',['lexdec','heid','primingHeid','primingHeidPrevRT','selfPacedReadingHeid',
                    'beginningReaders','imaging','twente','english','ratings','sizeRatings','weightRatings','durationsOnt']),
                    ('afex',['fhch2010','stroop','ks2013.3','sk2011.1','sk2011.2']),
                    ('mousetrap',['KH2017_raw','mt_example_raw'])]:
        for label in labels:
            try:
                d=data(k,label)
                print(k,label,d.shape,','.join(map(str,list(d.columns[:36]))))
            except Exception as e:print(label,type(e).__name__,str(e)[:90])

def design():
    rows=[]
    for k,label in [('languageR','lexdec'),('languageR','weightRatings'),('languageR','beginningReaders'),
                    ('languageR','primingHeid'),('mousetrap','KH2017_raw')]:
        t=data(k,label)
        a,b,c=('subject_nr','count_trial','Exemplar')if k=='mousetrap'else('Subject','Trial','Word')
        p=t.sort_values([a,b]);g=p.groupby(a,observed=True)
        assert not p.duplicated([a,b]).any()
        y=g[c].agg(tuple);z=g[c].agg(frozenset)
        rows.append(dict(package=k,label=label,n=len(y),rows=len(t),items=t[c].nunique(),sets=z.nunique(),
            orders=y.nunique(),unique_items=int((z.map(len)==y.map(len)).sum()),
            complete=int((z.map(len)==t[c].nunique()).sum()),first=t[b].min(),last=t[b].max()))
    dst=ROOT/'results/S337';dst.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(dst/'design.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))

def extract():
    assert (ROOT.parent/'scratch/drive/jobs/Behaviors-337.reassembled').exists()
    from scipy.stats import chisquare
    q=data('afex','stroop');assert len(q)==246600
    assert q.rt.isna().equals(q.acc.isna())and q.acc.isna().sum()==14383
    assert set(q.acc.dropna())=={0,1}
    assert set(q.congruency)=={'incongruent','congruent'}and set(q.condition)=={'control','deplete'}
    assert q.groupby('pno',observed=True).study.nunique().eq(1).all()
    dst=BASE/'s339arrays';dst.mkdir(exist_ok=True)
    rows=[]
    for tag,d in q.groupby('study',observed=True):
        p=d.sort_values(['pno','condition','trialnum'])
        assert not p.duplicated(['pno','condition','trialnum']).any()
        assert p.groupby(['pno','condition'],observed=True).size().eq(180).all()
        n=p.pno.nunique();v=p.trialnum.to_numpy().reshape(n,2,180)
        assert (v==np.arange(1,181)).all()
        def panel(x):return x.to_numpy().reshape(n,2,20,9)
        assert panel(p.condition.eq('deplete'))[:,1].all()
        x=panel(p.congruency.eq('incongruent')).astype(float)
        good=panel(p.acc.eq(1)).astype(float)
        avail=panel(p.acc.notna()).astype(float)
        fail=panel(p.acc.eq(0)).astype(float)
        clock=panel(p.rt.fillna(0.)).astype(float)
        assert np.array_equal(good+fail,avail)and np.isfinite(clock).all()
        assert (x.sum(-1)==3).all()
        h=x@2**np.arange(9)
        _,count=np.unique(h,return_counts=True);assert len(count)==84
        # Clustered diagnostics: deviations at single ordinal positions
        # and serial coincidences. Do not count blocks as participants.
        def z(a):return (a.mean(0)/(a.std(0,ddof=1)/np.sqrt(n)))
        pos=z(x.mean(axis=(1,2))-1/3)
        repeat=z((h[:,:,1:]==h[:,:,:-1]).mean(axis=(1,2))-1/84)
        paired=z((h[:,0]==h[:,1]).mean(1)-1/84)
        rows.append(dict(study=int(tag),n=n,records=len(p),missing=p.rt.isna().sum(),blocks=h.size,
            distinct_orders=np.unique(h.reshape(-1,20),axis=0).shape[0],patterns=len(count),
            min_count=count.min(),max_count=count.max(),pearson=chisquare(count).statistic,
            nominal_p=chisquare(count).pvalue,max_abs_ordinal_t=abs(pos).max(),repeat_t=repeat,pair_t=paired))
        file=dst/f'study{tag}.npz'
        out=dict(x=x,correct=good,available=avail,error=fail,time=clock)
        np.savez_compressed(file,**out)
        with np.load(file,allow_pickle=False)as f:
            for key,val in out.items():np.testing.assert_array_equal(f[key],val)
    r=pd.DataFrame(rows);assert r.n.sum()==685
    target=ROOT/'results/S339';target.mkdir(exist_ok=True)
    r.to_csv(target/'assignment.csv',index=False)
    print(r.round(4).to_string(index=False))
if __name__=='__main__':design();extract()
