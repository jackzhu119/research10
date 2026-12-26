"""S286a. Derive 2-back contrasts independently of task and response data."""
from pathlib import Path
import sys,re
import numpy as np
import pandas as pd
from collections import Counter
from itertools import chain
from hashlib import sha256
from replay_orders import unpack
ROOT=Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT/'audit'))
from replay_source import events

DATA=('on004816','on004817')
def tables(base,k):
    yield from sorted(chain(events(base,k,'ref'),events(base,k,'rep')))
def native(base,k,p):
    vhdr=base/'s282aux'/k/p.replace('_events.tsv','_eeg.vhdr')
    lines=vhdr.with_suffix('.vmrk').read_text(encoding='utf-8-sig',errors='replace').splitlines()
    marks=[l.split('=',1)[1].split(',')for l in lines if re.match(r'^Mk[0-9]+=',l)]
    e=np.array([int(v[2])-1 for v in marks if v[0]=='Event' and v[1].replace(' ','')=='E1'])
    return vhdr,marks,e

def logic(d):
    assert len(d)==3456
    def a(col):
        return d[col].to_numpy(int).reshape(96,36)
    assert np.all(a('sequencenumber')==np.arange(96)[:,None])
    assert np.all(a('stimnumber')==np.arange(36))
    ids=a('streamnumber')[:,0]
    assert np.all(ids[:,None]==a('streamnumber'))
    label=a('condition')[:,0];assert np.all(label[:,None]==a('condition'))
    pair=np.array([np.flatnonzero(ids==s)for s in np.unique(ids)])
    assert pair.shape==(48,2)and (label[pair].sum(1)==1).all()
    flags=[];tokens=[];mismatch=[];problems=[]
    for typ in ['object','letter']:
        token=a(typ+'stimnumber')
        name=d[typ+'stim'].to_numpy().reshape(96,36)
        m=np.zeros_like(token)
        m[:,2:]=token[:,2:]==token[:,:-2]
        assert ((name[:,2:]==name[:,:-2])==m[:,2:]).all()
        assert (token[pair[:,0]]==token[pair[:,1]]).all()
        both=m.copy();both[:,:-2]|=m[:,2:]
        mismatch.append(np.count_nonzero(m!=a(typ+'target')))
        problems.append(np.count_nonzero(both!=a(typ+'target')))
        flags.append(m);tokens.append(token)
    return np.stack(tokens,-1),np.stack(flags,-1),label,ids,pair,dict(
        flag_second_errors=sum(mismatch),flag_both_errors=sum(problems),
        chosen_errors=np.count_nonzero((np.where(label[:,None],flags[1],flags[0]))!=a('is2back')))
def key(x):
    return sha256(np.array(x,'<i4').tobytes()).hexdigest()
def clock(d,vh,marks,e):
    # Native E1 = stimulus trigger, at a zero-based EEG offset. All rows
    # must agree simultaneously. Do not infer an optical onset from it.
    assert 'SamplingInterval=1000' in vh.read_text(errors='ignore').splitlines()
    t=d.onset.to_numpy(float);assert len(t)==len(e)
    ok=[j for j in (1000,4)if np.allclose(t*j-4,e,rtol=0,atol=1.e-6)]
    if len(ok)!=1:raise ValueError('unresolved onset factor')
    f=ok[0];dur=d.duration.to_numpy(float)
    end=np.array([int(v[2])-1 for v in marks if v[0]=='Event' and v[1].replace(' ','')=='E2'])
    assert len(end)==len(e) and (e<end).all() and (e[1:]>end[:-1]).all()
    assert len(set(dur))==1
    span=(end-e)
    return dict(multiplier=f,deviation=float(np.abs(t*f-4-e).max()),reported_duration=dur[0],
      median_visible_ms=np.median(span),min_visible_ms=span.min(),max_visible_ms=span.max(),
      median_repeat_ms=np.median(np.diff(e.reshape(96,36))))
def oneset(base,k,p,b):
    ident=p.split('/')[0]
    d=unpack(b)
    token,m,y,ids,pair,problems=logic(d)
    vh,marks,e=native(base,k,p)
    timing=clock(d,vh,marks,e)
    pos=np.rint(d.onset.to_numpy(float)*timing["multiplier"]).astype(int)
    gap=e-pos
    cnt=Counter(v[1].replace(' ','')for v in marks)
    # Reconcile positions at millisecond precision, not by picking a temporal classifier.
    script=key(token);series=key(y)
    data=dict(dataset=k,person=ident,rows=len(d),streams=len(pair),phase=y[0],
       exceptions=np.count_nonzero(y!=(y[0]^np.arange(96)%2)),
       opposite_parity=np.count_nonzero(np.diff(pair,axis=1)%2),
       physical_repeats=m.sum(),joint=m.prod(2).sum(),m_equal=np.count_nonzero((m.sum(1)==2).all(1)),
       chosen=d.is2back.astype(int).sum(),resp=np.sum(d.rt.astype(float)>0),
       nonnumeric=d.response.eq('NaN').sum(),bids_msec_max=np.abs(d.onset.to_numpy(float)*timing["multiplier"]-pos).max(),
       marks=len(e),unique_matches=len(np.unique(pos)),min_gap_ms=gap.min(),max_gap_ms=gap.max(),
       gap_mode_ms=Counter(gap).most_common()[0][0],gaps=len(set(gap)),script=script,condition=series,
       flags=key(m),id_order=key(ids),**timing,**problems)
    rec=[]
    for i,j in pair:
        rec.append(dict(dataset=k,person=ident,code=key(token[i]),mask=key(m[i]),
                  index=ids[i],first=i,second=j,label=y[i],other=y[j],a=(m[i,:,0]!=m[i,:,1]).sum()))
    return data,rec,cnt

def audit(base):
    ds=[];rows=[];cs=[]
    for k in DATA:
        for p,b in tables(base,k):
            x,y,c=oneset(base,k,p,b);ds.append(x);rows.extend(y);cs.extend(dict(dataset=k,marker=r,n=n)for r,n in c.items())
    d=pd.DataFrame(ds);g=pd.DataFrame(rows);t=pd.DataFrame(cs)
    store=base/'s286a';dst=ROOT/'results/S286'
    for f in store,dst:f.mkdir(parents=True,exist_ok=True)
    d.to_csv(store/'receipts.csv',index=False);g.to_csv(store/'pairs.csv',index=False)
    t.groupby(['dataset','marker']).n.sum().to_csv(store/'markers.csv')
    a=d.groupby('dataset')
    r=a[['rows','streams','phase','exceptions','opposite_parity','physical_repeats','joint','m_equal','chosen','resp',
         'nonnumeric','marks','unique_matches','flag_second_errors','flag_both_errors','chosen_errors']].sum().join(
         a.agg(people=('person','nunique'),min_gap_ms=('min_gap_ms','min'),max_gap_ms=('max_gap_ms','max'),
                min_mode=('gap_mode_ms','min'),max_mode=('gap_mode_ms','max'),max_gaps=('gaps','max'),
                rounding_ms=('bids_msec_max','max'),orders=('script','nunique'),cue_orders=('condition','nunique')))
    r.to_csv(dst/'flags.csv');print(r.T)
    times=d.groupby(['dataset','multiplier','reported_duration']).agg(
          files=('person','nunique'),rows=('rows','sum'),max_error_samples=('deviation','max'),
          min_visible_ms=('min_visible_ms','min'),max_visible_ms=('max_visible_ms','max'),
          median_visible_ms=('median_visible_ms','median'),median_interval_ms=('median_repeat_ms','median'))
    times.to_csv(dst/'timing.csv');print(times.to_string())
    q=[]
    for k in DATA:
        v=d[d.dataset==k];h=g[g.dataset==k]
        for mode in ['other-person','other-experiment','other-experiment-different-code']:
            ref=d[d.dataset==k]if mode=='other-person'else d[d.dataset!=k]
            f=g[g.dataset==ref.dataset.iloc[0]];same=mode=='other-experiment'
            for _,u in v.iterrows():
                z=ref if same else ref[ref.person!=u.person]
                tr=f if same else f[f.person!=u.person]
                test=h[h.person==u.person]
                target=tr.groupby('code').label.mean()
                # only for exact physical matches, conditional on first visit
                obs=test.code.map(target).to_numpy()
                hit=(np.sign(obs-.5)*(test.label.to_numpy()-.5)+.5)
                clock=np.sign(z.phase.mean()-.5)*(u.phase-.5)+.5
                q.append(dict(dataset=k,reference=mode,person=u.person,scripts=(u.script==z.script).any(),
                      cues=(u.condition==z.condition).any(),target_paths=(u['flags']==z['flags']).any(),
                      id_orders=(u.id_order==z.id_order).any(),n=len(test),stream=test.code.isin(tr.code).sum(),
                      mask=test['mask'].isin(tr['mask']).sum(),first_credit=np.nansum(hit),
                      same_script_and_cue=((u.condition==z.condition)&(u.script==z.script)).any(),
                      clock_credit=clock))
    z=pd.DataFrame(q)
    z.to_csv(store/'matches.csv',index=False)
    m=z.drop(columns='person').groupby(['dataset','reference']).sum()
    m['clock_accuracy']=z.groupby(['dataset','reference']).clock_credit.mean()
    m.to_csv(dst/'matches.csv');print(m.to_string())
    s=g.groupby('dataset').agg(distinct=('code','nunique'),distinct_mask=('mask','nunique'),n=('index','size'),
        contrast_min=('a','min'),contrast_max=('a','max'),no_contrast=('a',lambda a:(a==0).sum()))
    s.to_csv(dst/'contrast.csv');print(s.to_string())
    print(d[['marks','unique_matches','min_gap_ms','max_gap_ms','gap_mode_ms','gaps']].value_counts().head(12))
    print(t.groupby(['dataset','marker']).n.sum().sort_values(ascending=False)[:15])
if __name__=='__main__':audit(Path(sys.argv[1]))
