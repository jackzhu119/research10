"""S446. Paired sessions and repeated-person checks in hardware-tagged BI2013a.
File number and participant number are never model covariates. Existing scores only.
"""
from itertools import combinations
import numpy as np
import pandas as pd
from first_order import BASE,tab
from marker_inference import read,metrics,adjust
from appliance_eeg import idx,interval
from composition_scores import sign_test

G='bi2013'
PHASES=['adaptive_training','adaptive_online','nonadaptive_training','nonadaptive_online']
CONTRASTS=[(0,2),(1,3),(1,0),(3,2)]
PRIMARY=['order','eeg','graph','joint']

def metadata(r):
    if r.matrix.isna().any()or r.matrix.duplicated().any():raise ValueError('repeated source matrix')
    if r.duplicated(['person','session','phase']).any()or r.duplicated(['person','session','run']).any():
        raise ValueError('duplicate visit entry')
    for (p,j),u in r.groupby(['person','session']):
        if sorted(u.phase)!=sorted(PHASES):raise ValueError('unpaired phase')
    return r.assign(intact=(r.bad_segments==0)&(r.onsets==12*r.complete)&
        (r.possible==r.complete)&(r.unknown_markers==0)&(r.nan_marker==0)&(r.nonfinite_samples==0))

def links(r,m,y):
    r=metadata(r)
    assert len(r)==292 and r.person.nunique()==24 and r.fs.eq(512).all()
    assert r.groupby('person').session.nunique().value_counts().to_dict()=={1:17,8:7}
    z=m.rename(columns={'index':'ordinal'}).copy()
    assert not z.duplicated(['source','ordinal']).any()
    z['ix']=np.arange(len(z))
    q=z.merge(r[['key','person','phase','session','run','intact']],left_on=['source','person','phase'],
            right_on=['key','person','phase'],validate='many_to_one',how='left')
    assert q.key.notna().all() and np.array_equal(q.ix,np.arange(len(m)))
    q['eligible']=y.sum(1)==2
    assert q.eligible.sum()==r.possible.sum()
    tab(446,'filenames',r.groupby(['phase','run'],as_index=False).agg(
        people=('person','nunique'),files=('key','size'),distinct_matrices=('matrix','nunique'),
        intact=('intact','sum'),groups=('possible','sum')))
    return q

def compare_status(x,people):
    lengths=np.array(list(map(len,x)))
    assert len(x)==len(people)>1 and lengths.min()>0
    series=lambda n:[np.packbits(w[:n],axis=None).tobytes() for w in x]
    whole=list(zip(lengths,series(None)))
    cut=series(lengths.min())
    def count(t):
        other={(i,j)for i,j in combinations(range(len(t)),2)if t[i]==t[j] and people[i]!=people[j]}
        return len(other),len({p for pair in other for p in pair})
    a,b=count(whole);c,d=count(cut)
    return dict(files=len(x),distinct=len(set(whole)),min_groups=lengths.min(),max_groups=lengths.max(),
           unique_at_min=len(set(cut)),across_person_matches=a,files_with_match=b,
           across_person_prefix_matches=c,files_with_prefix=d)

def audit_scripts(q,y):
    rows=[]
    # Within-file chronological tag sequences are for comparison only.
    v=q[q.intact&q.eligible]
    for tag,phases in [(t,[t])for t in PHASES]+[('training',PHASES[::2]),('online',PHASES[1::2])]:
        a=[];p=[]
        for _,m in v[v.phase.isin(phases)].groupby('source'):
            s=m.sort_values('ordinal')
            np.testing.assert_array_equal(s.ordinal,np.arange(len(s)))
            a.append(y[s.ix]);p.append(s.person.iloc[0])
        rows.append(dict(phase=tag,**compare_status(a,p)))
    tab(446,'script_integrity',rows)

def scores(q,y,subset):
    u=q[q.eligible&((q.person!=1)|(subset=='all'))].set_index('ix')
    a=pd.read_csv(BASE/'s423out/bi2013/scored.csv.gz')
    b=a[(a['subset']==subset)&(a.tag=='pooled')]
    assert b.groupby('person').fold.nunique().eq(1).all()
    assert np.array_equal(b.person,u.loc[b.ix,'person']) and np.array_equal(b.phase,u.loc[b.ix,'phase'])
    t=b.pivot(index='ix',columns='model',values='auc').loc[:,['position','interval','order','graph','pre','eeg','joint']]
    if subset=='no_pilot':
        supplements=[]
        for phase in PHASES:
            r=pd.read_csv(BASE/'s434out'/('bi2013-'+phase+'.csv.gz'))
            assert np.array_equal(r.person,u.loc[r.ix,'person'])
            A=r.pivot(index='ix',columns=['model','view'],values='auc')
            C=A.loc[:,[('single','real'),('graph_real','real'),('joint_graph','real'),
                  ('cosine_real','real'),('joint_cosine','real'),('joint_cosine','clock'),('joint_cosine','disjoint')]].copy()
            C.columns=['phase_eeg','phase_graph','phase_joint_graph','phase_cosine','phase_joint_cosine',
                       'phase_joint_clock','phase_joint_disjoint']
            with np.load(BASE/'s451out'/('bi2013_'+phase+'.npz'),allow_pickle=False)as s:
                I=s['I']
                np.testing.assert_array_equal(I,u.index[u.phase.eq(phase)])
                np.testing.assert_array_equal(C.index,I)
                np.testing.assert_array_equal(s['Y'],y[I])
                np.testing.assert_array_equal(s['who'],u.loc[I,'person'])
                for k in ['timing','cosine','joint_timing','joint_cosine','gap','eeg']:
                    C['transfer_'+k]=metrics(s[k],s['Y'])['auc']
                np.testing.assert_allclose(C['phase_eeg'],C.pop('transfer_eeg'),rtol=0,atol=1e-12)
            C['phase_clock_delta']=C['phase_joint_clock']-C['phase_joint_disjoint']
            C['phase_graph_gain']=C['phase_joint_graph']-C['phase_eeg']
            supplements.append(C)
        t=t.join(pd.concat(supplements),validate='one_to_one')
    np.testing.assert_array_equal(t.index,u.index)
    assert np.isfinite(t.to_numpy()).all()
    a=u[['person','session','intact','phase','source']].join(t,validate='one_to_one')
    return a.groupby(['person','session','phase'],as_index=False).agg(
           dict({key:'mean'for key in t.columns},intact='all',source='size')).rename(columns={'source':'groups'}),list(t.columns)

def paired(s,l,r,heads):
    def side(p):
        return s[s.phase==p].set_index(['person','session'])[heads]
    a,b=side(l),side(r)
    if a.index.has_duplicates or b.index.has_duplicates:raise ValueError('duplicate phase')
    common=a.index.intersection(b.index)
    return (a.loc[common]-b.loc[common]).groupby(level=0).mean(),len(common)

def report():
    r,m,z=read(G)
    u=links(r,m,z['labels'])
    audit_scripts(u,z['labels'])
    dest=BASE/'s446out'
    dest.mkdir(exist_ok=True,parents=True)
    out=[];eff=[];rep=[]
    for subset in ('no_pilot','all'):
        t,cols=scores(u,z['labels'],subset)
        t.to_csv(dest/(subset+'_visits.csv'),index=False)
        head=['order','eeg','graph','joint']
        if subset=='no_pilot':head+=['transfer_timing','transfer_cosine','phase_clock_delta']
        for tag,v in [('all_visits',t),('first_visit',t[t.session==1]),
                      ('complete_files',t[t.intact])]:
            for phase,a in v.groupby('phase'):
                b=a.groupby('person')[cols].mean()
                I=idx(G,[0]*len(b),seed=446)
                for name,x in b.items():
                    out.append(dict(sample=subset,support=tag,phase=phase,model=name,people=len(b),
                        visits=len(a),groups=a.groups.sum(),**interval(x.to_numpy(),I)))
            for i,j in CONTRASTS:
                delta,n=paired(v,PHASES[i],PHASES[j],head)
                B=idx(G,[0]*len(delta),seed=446)
                for name,x in delta.items():
                    pos,neg,p=sign_test(x.to_numpy())
                    eff.append(dict(sample=subset,support=tag,left=PHASES[i],right=PHASES[j],
                               model=name,people=len(delta),visits=n,pos=pos,neg=neg,p=p,
                               **interval(x.to_numpy(),B)))
        if subset=='all':continue
        for phase,a in t.groupby('phase'):
            for key in head:
                v=a.pivot(index='person',columns='session',values=key).reindex(columns=list(range(1,9))).dropna()
                L=v[1];R=v.iloc[:,1:].mean(1)
                m=0 if key=='phase_clock_delta'else .5
                rep.append(dict(phase=phase,model=key,complete_people=len(v),visits=v.size,
                    first=L.mean(),later=R.mean(),above_both=((L>m)&(R>m)).sum(),
                    above_visits=(v>m).to_numpy().sum(),**interval((R-L).to_numpy(),idx(G,[0]*len(v),seed=446))))
    p=[x.copy()for x in eff if x['sample']=='no_pilot'and x['support']=='all_visits'and x['model']in PRIMARY]
    assert len(p)==16
    for a,h in zip(p,adjust([x['p']for x in p])):a['holm']=h
    for key,data in [('matched_auc',out),('matched_effects',eff),('matched_primary',p),('repeat',rep)]:tab(446,key,data)
    print(pd.DataFrame(p)[['left','right','model','people','visits','estimate','holm']].round(5).to_string(index=False))
if __name__=='__main__':report()
