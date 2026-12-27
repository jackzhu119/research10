"""S447, S448, S454, S460. Independent sources and co-recorded stream assembly.
This module only prepares source fits, verifies sample-level alignment, and
defines the independent units used by all paired readouts.
"""
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
from additional_marker_sources import COUNT
from dual_views import HOME,order
from dual_clock import HOME as LAGS,MODES
from first_order import BASE,tab
from marker_inference import read,folds_by_subject,sufficient,direction,event_fit,adjust
from clock_transfer import site
from censored_gaps import HOME as SIGN
from relative_times import MODES as CHANNELS
from terminal_observers import density
from frozen_schedule import erp_cache,nested_erp
from composition_scores import sign_test
from appliance_eeg import idx,interval
from rotation_decomposition import save

OUT=BASE/'s454out'
GROUPS=('bi2014b','bi2015b')

def loadfile(path):
    with np.load(path)as a:return dict(a)

def source_erp():
    r,m,z=read('bi2015')
    active=(m.person!=1).to_numpy()&(z['labels'].sum(1)==2)
    assert len(set(m.person[active]))==42
    Y=z['labels'][active]
    cols={}
    for var in ['pre','post']:
        X=z[var][active]
        cols[var]=direction([sufficient(X[j:j+500],Y[j:j+500])for j in range(0,len(X),500)])
    assert cols['pre'].shape==(256,) and cols['post'].shape==(384,)
    assert all(np.isfinite(w).all()for w in cols.values())
    save(OUT/'erp.npz',**cols)
    tab(454,'source',[dict(source='BI2015a',participants=m.person[active].nunique(),files=r.key.nunique(),
        used_files=m.source[active].nunique(),eligible=active.sum(),including_pilot=len(active),pilot=(m.person==1).sum(),
        rejected_nonpilot=((m.person!=1).to_numpy()&~active).sum(),positive=Y.sum(),all_events=Y.size,
        pre_norm=np.linalg.norm(cols['pre']),post_norm=np.linalg.norm(cols['post']))])
    print('ERP source',active.sum(),Y.shape,flush=True)

def source_timing():
    site0=site('vr')
    i=np.flatnonzero(site0.sel)
    who=site0.who[i];Y=site0.Y[i];P=site0.P[i]
    assert len(Y)==2400
    T=np.zeros(Y.shape,int)
    for key,v in site0.m.iloc[i].groupby('source',sort=False):
        dest=np.searchsorted(i,v.index)
        p=v.person.iloc[0];dev=v.phase.iloc[0]
        assert len(dest)==60 and v.person.nunique()==v.phase.nunique()==1
        assert np.array_equal(v['index'].to_numpy(),np.arange(60))
        s=loadfile(SIGN/dev/('%02d.npz'%p))['lag'][:,CHANNELS.index('sign')]
        T[dest]=s
    assert np.all((T>0).any(1))
    h=folds_by_subject(who)
    E=nested_erp(P,h,erp_cache(P,Y,h))
    L=np.full(Y.shape,np.nan)
    for k in range(5):
        tr=h!=k;te=~tr
        assert set(who[tr]).isdisjoint(who[te])
        L[te]=density(T[tr],Y[tr],T[te])
    assert np.isfinite(L).all()
    w=event_fit(np.stack([E,L],axis=-1),Y)
    # The sign transfer observer consumes only source labels and time histograms.
    save(OUT/'timing.npz',T=T,Y=Y,w=w)
    tab(460,'source',[dict(source='Cattan',people=len(set(who)),sessions=site0.m.iloc[i].source.nunique(),
          exposures=len(Y),positives=Y.sum(),clock_censored=(T==0).sum(),eeg=w[0],clock=w[1])])
    print('source',T.shape,w)

def validate_roster(c,roles):
    # S468. Group membership is an identity field, not an onset ordinal.
    if c.shape!=roles.shape or c.ndim!=2 or c.shape[1]!=12:raise ValueError('12 IDs required')
    complete=np.all(np.sort(c,axis=1)==np.arange(12),axis=1)
    if not np.isin(roles,[0,1,2]).all():raise ValueError('unknown role')
    def counts(k):
        return np.stack([np.sum((roles==k)&(c//6==j),axis=1)for j in range(2)],axis=1)
    A=(counts(1)==1).all(1);B=counts(2)
    return complete,(A & (B==0).all(1)).astype(int)+2*(A & (B==1).all(1))

def routed(a,S,Y):
    if not np.all(np.sort(a.clean,axis=1)==np.arange(12)):raise ValueError('invalid roster')
    p=np.argsort(a.clean,axis=1)
    return np.take_along_axis(S,p,axis=1),np.take_along_axis(Y,p,axis=1)

def exposures(g,limit=None):
    if g not in GROUPS:raise ValueError(g)
    assert order(g)
    receipts=sorted((HOME/g).glob('??/recordings.csv'))
    if limit is not None:receipts=receipts[:limit]
    meta=[];rows=[];refs=[]
    for receipt in receipts:
        batch=receipt.parent.name
        r=pd.read_csv(receipt)
        meta.append(r)
        for rec in r.itertuples():
            raw=loadfile(receipt.parent/(rec.source+'.npz'))
            ix=raw['ordinal']
            q=loadfile(LAGS/g/batch/(rec.source+'.npz'))
            np.testing.assert_array_equal(q['ix'],ix)
            ticks=raw['ticks']
            assert len(ticks)==rec.groups
            D=np.diff(np.column_stack([ticks,raw['stop']]),axis=1)
            D[~raw['has_stop'],-1]=0
            assert (D[:,:-1]>0).all()and np.all(D[:,-1]>=0)
            # Ranks can use other unlabeled clocks only. Do not restrict the
            # reference to response-supported groups or EEG availability.
            refs.append(dict(D=D[raw['has_stop']],pair=np.full(raw['has_stop'].sum(),rec.pair)))
            onset=D[ix,:-1]
            assert q['lag'].shape==(len(ix),4,12)
            input_keys=['pre','post']
            annotation=['clean','valid','role','kind','width','has_stop','canonical']
            sub={k:raw[k]for k in input_keys}
            sub.update({k:raw[k][ix]for k in annotation})
            n=len(ix)
            assert sub['pre'].shape==(n,2,12,256) and sub['post'].shape==(n,2,12,384)
            assert all(np.isfinite(x).all()for x in sub.values())
            rows.append(dict(**sub,pair=np.full(n,rec.pair),session=np.full(n,rec.session),
                       source=np.repeat(rec.source,n),ix=ix,D=D[ix],lag=q['lag']))
    log=pd.concat(meta,ignore_index=True)
    if log.source.duplicated().any()or log.duplicated(['pair','session']).any():
        raise ValueError('duplicate pair-session')
    if limit is None:assert log.pair.nunique()==COUNT[g]
    d=SimpleNamespace(**{k:np.concatenate([r[k]for r in rows])for k in rows[0]})
    d.g=g;d.log=log
    d.ref=np.concatenate([x['D']for x in refs])
    d.owner=np.concatenate([x['pair']for x in refs])
    assert len(d.ref)==log.terminal.sum()
    assert np.all(d.ref>0)
    assert len(d.pair)==(log.groups-log.no_eeg).sum()
    for k,u in [(1,'usable_single'),(2,'usable_dual')]:
        assert (d.valid&(d.kind==k)).sum()==log[u].sum()
    assert np.all(np.sort(d.clean[d.valid],axis=1)==np.arange(12))
    d.chronological=d.valid&(d.kind>0)
    roster,newkind=validate_roster(d.clean,d.role)
    if (log.mixed!=0).any()or (log.alias_disagree!=0).any():
        raise ValueError('inspect mixed statuses at source')
    assert np.array_equal(newkind[d.chronological],d.kind[d.chronological])
    if g==GROUPS[0]:
        assert np.array_equal(d.chronological,roster&(newkind>0))
    d.valid=roster
    d.kind=newkind
    d.good=d.valid&(d.kind>0)
    assert d.good.any()
    d.cleanfile=np.isin(d.source,log.source[(log.incomplete==0)&(log.mixed==0)&(log.alias_disagree==0)
                   &(log.codes_unknown==0)&(log.no_eeg==0)&(log.terminal==log.groups)])
    d.cleanfile&=~np.isin(d.source,np.unique(d.source[~d.good]))
    d.match=np.zeros(len(d.pair),bool)
    for group in np.unique(d.pair):
        p=(d.pair==group)&d.good
        required=(1,2)if g==GROUPS[0]else (1,2,3,4)
        if all((p&(d.session==s)&(d.kind==k)).any()for s in required for k in ([1]if g==GROUPS[0]else [1,2])):
            d.match[d.pair==group]=True
    return d

def subset(d,m):
    if np.sum(m)==0:raise ValueError('empty view')
    return SimpleNamespace(**{k:(v[m]if isinstance(v,np.ndarray)and k not in ('ref','owner')else v)
                              for k,v in vars(d).items()})

def basic_checks(g):
    d=exposures(g)
    f=d.log
    def counts(ff,fields):
        # The extraction receipts precede the S468 identity check. Preserve the
        # original mechanical counts under unambiguous names for reproducibility.
        v=ff[fields].sum().to_dict()
        for k in ['single','dual','other','canonical','usable_single','usable_dual']:
            if k in v:v['chronological_'+k]=v.pop(k)
        ix=np.isin(d.source,ff.source)&d.good
        assert ix.sum()<=v['groups']
        return dict(**v,eligible_single=(ix&(d.kind==1)).sum(),
                    eligible_dual=(ix&(d.kind==2)).sum(),eligible=ix.sum())
    out=[]
    for h,ff in [('all',f),('nonpilot',f[f.pair!=1])]:
        m=np.isin(d.source,ff.source)
        z=ff.drop(columns=['source','pair','file','eeg1','eeg2','session','width_min','width_max'])
        repeated=pd.concat([ff.eeg1,ff.eeg2]).duplicated().sum()
        out.append(dict(dataset=g,sample=h,pairs=ff.pair.nunique(),files=len(ff),
            complete_role_pairs=len(set(d.pair[m&d.match])),clean_exposures=(m&d.cleanfile&d.good).sum(),
            width_min=ff.width_min.min(),width_max=ff.width_max.max(),reused_raw_streams=repeated,
            **counts(ff,z.columns)))
    tab(454,g+'_coverage',out)
    cols=[]
    for session,ff in f[f.pair!=1].groupby('session'):
        info=counts(ff,['groups','no_eeg','usable_single','usable_dual','other','canonical','terminal'])
        cols.append(dict(dataset=g,session=session,pairs=ff.pair.nunique(),**info))
    tab(454,g+'_sessions',cols)
    denom=[]
    for label,keep in [('all',np.ones(len(d.pair),bool)),('nonpilot',d.pair!=1)]:
        for q in [0]+sorted(set(d.session[keep])-{0}):
            m=keep if q==0 else keep&(d.session==q)
            denom.append(dict(dataset=g,sample=label,session='all'if q==0 else str(q),pairs=len(set(d.pair[m])),
                recorded=len(d.pair[m]),complete_id=d.valid[m].sum(),eligible=d.good[m].sum(),
                single=(m&d.good&(d.kind==1)).sum(),dual=(m&d.good&(d.kind==2)).sum(),
                chronological=(m&d.chronological).sum(),recovered=(m&d.good&~d.chronological).sum()))
    tab(468,g+'_identity',denom)
    print(g,'coverage',len(f),len(d.pair),d.good.sum(),len(set(d.pair[d.match])))

def by_pair(a,vals,mask=None):
    if mask is None:mask=np.ones(len(a.pair),bool)
    if not mask.any():raise ValueError('empty mask')
    t=pd.DataFrame(vals)
    if not np.isfinite(t.to_numpy()).all():raise ValueError('nonfinite result')
    t['pair']=a.pair;t['session']=a.session
    return t[mask].groupby(['pair','session']).mean().groupby(level=0).mean()

def compare(meta,b,comparisons,seed):
    B=idx('pair',[0]*len(b),seed=seed)
    scores=[];stats=[]
    for name,z in b.items():
        scores.append(dict(**meta,pairs=len(b),method=name,**interval(z.to_numpy(),B)))
    for l,r,key in comparisons:
        values=(b[l]-b[r]).to_numpy()
        pos,neg,p=sign_test(values)
        stats.append(dict(**meta,pairs=len(b),contrast=key,left=l,right=r,pos=pos,neg=neg,p=p,**interval(values,B)))
    return scores,stats

def corrected(stats):
    return [dict(**r,holm=p)for r,p in zip(stats,adjust([x['p']for x in stats]))]

if __name__=='__main__':
    for i in sys.argv[1:]:
        if i=='erp':source_erp()
        elif i=='timing':source_timing()
        elif i=='preview':
            for g in GROUPS:
                if (HOME/g/'01/recordings.csv').exists():
                    d=exposures(g,1)
                    print('preview',g,len(d.pair),d.pre.shape,d.post.shape)
        else:basic_checks(i)
