"""S439. Aligned-position scoring with no script realignment and no subject reuse."""
import sys
import numpy as np
import pandas as pd
from calibration_checks import DEST as RAW, fingerprint
from first_order import BASE,tab
from marker_inference import read,infer,metrics,features,event_fit,folds_by_subject,adjust
from appliance_eeg import idx,interval
from composition_scores import sign_test
OUT=BASE/'s439out'


def grouping(g,r,m,z):
    rows=[]
    for (subject,phase,source),v in m.groupby(['person','phase','source']):
        j=v.index.to_numpy()
        if len(j)==0:continue
        meta=r[r.key==source].iloc[0]
        q=z['labels'][j]
        y=q.ravel()
        markers=z['gaps'][j].ravel()
        if g=='bi2012':
            with np.load(RAW/('%02d.npz'%subject))as a:
                y=a[phase+'_status']
                markers=a[phase+'_t']
        cols={'full_flags':y,'markers':markers,'complete_labels':q,'complete_gaps':z['gaps'][j],
              'post':z['post'][j],'pre':z['pre'][j]}
        if g in ('vr','bi2014'):cols['identity']=z['clean'][j]
        row=dict(g=g,phase=phase,source=source,person=subject,clean=int(meta.bad_segments==0),
                    groups=len(v),onsets=meta.onsets,remainder=meta.remainder,
                    **{k:fingerprint(a)for k,a in cols.items()})
        if g!='bi2012':
            for key in ('markers','full_flags'):row.pop(key)
        rows.append(row)
    a=pd.DataFrame(rows)
    a.to_csv(OUT/(g+'_digests.csv'),index=False)
    records=[]
    for phase,b in a.groupby('phase'):
        for key in a.columns[8:]:
            c=b[key].value_counts()
            records.append(dict(g=g,phase=phase,n=len(b),field=key,unique=len(c),repeated=c[c>1].sum(),
                    maximum=c.max(),pairs=(c*(c-1)//2).sum()))
    tab(439,g+'_checks',records)
    return a


def chronological_models(z,m,g):
    # No alignment by labels. A complete repetition always occupies its original index.
    y=z['labels'].astype(bool);p=m.person.to_numpy()
    j=m['index'].to_numpy()
    ids=np.arange(len(j))
    h=folds_by_subject(p)
    assert all(v['index'].is_monotonic_increasing and v['index'].is_unique for _,v in m.groupby('person'))
    K=j.max()+1
    scr={k:np.zeros(y.shape)for k in ('index','slot','interval','uniform')}
    coverage=np.zeros(len(p),int)
    prior=1/12*np.ones(12)*2
    Z=features(g,z,ids)['interval']
    for f in np.unique(h):
        tr,te=h!=f,h==f
        assert not set(p[tr])&set(p[te])
        w=event_fit(Z[tr],y[tr])
        scr['interval'][te]=Z[te]@w
        N=np.bincount(j[tr],minlength=K)
        F=np.zeros((K,12))
        np.add.at(F,j[tr],y[tr])
        assert not ((F>N[:,None]).any())
        scr['index'][te]=((F+prior)/(N[:,None]+1))[j[te]]
        scr['slot'][te]=(y[tr].sum(0)+prior)/(tr.sum()+1)
        coverage[te]=N[j[te]]
    assert np.allclose(scr['index'][coverage==0],1/6)
    rows=[]
    for who in np.unique(p):
        u=np.where(p==who)[0]
        s=y[u]
        count=s.sum(1)
        v=(count>0)&(count<12)
        if not v.any():continue
        scores={}
        for name,X in scr.items():
            scores[name]=metrics(X[u][v],s[v])
        # Expected held-recording origin null, enumerating all whole-repetition
        # shifts. The order inside a 12-tuple is unchanged. Include identity.
        x=scr['index'][u]
        H=x[:,:,None]-x[:,None,:]
        Q=((H>1.e-10)+.5*(abs(H)<=1.e-10)).mean(0)
        thr=np.sort(x,axis=1)[:,-2,None]
        tied=np.abs(x-thr)<=1.e-10
        high=x>thr+1.e-10
        P=(high+tied*((2-high.sum(1))/tied.sum(1))[:,None]).mean(0)
        Y=s[v];E=Y[:,:,None]&~Y[:,None,:]
        scores['rotations']=dict(auc=(E*Q).sum((1,2))/E.sum((1,2)),
                    recall=(P*Y).sum(1)/Y.sum(1))
        for name,terms in scores.items():
            rows.append(dict(person=who,model=name,groups=len(u),eligible=int(v.sum()),
                       supported=int((coverage[u]>0).sum()),**{k:np.mean(d)for k,d in terms.items()}))
    return pd.DataFrame(rows)


def prefixes(y,m):
    # Exact prefix in each distinct pair, from recording start, no offset search.
    people=[]
    for j,v in m.groupby('person'):
        people.append((j,v['index'].to_numpy(),y[v.index]))
    records=[]
    for i,(a,p,x)in enumerate(people):
        for b,q,v in people[i+1:]:
            n=min(len(p),len(q))
            ok=(p[:n]==q[:n])&(p[:n]==np.arange(n))&(x[:n]==v[:n]).all(1)
            first=int(np.cumprod(ok).sum())
            records.append(dict(a=a,b=b,groups=n,exact_prefix=first,
                     match_rows=ok.sum(),complete_both=int(first==n==len(p)==len(q))))
    return pd.DataFrame(records)


def summarize(g,d):
    result=[];tests=[]
    for (subset,phase),v in d.groupby(['subset','phase']):
        a=v[v.model=='index']
        info=dict(g=g,subset=subset,phase=phase,people=len(a),groups=a.groups.sum(),
                  valid=a.eligible.sum(),supported=a.supported.sum())
        ii=idx(g,[g]*len(a),seed=439)
        for metric in ['auc','recall']:
            x=v.pivot(index='person',columns='model',values=metric)
            for k in x:
                result.append(dict(**info,model=k,metric=metric,**interval(x[k].to_numpy(),ii)))
            for k in ['uniform','slot','rotations','interval']:
                u=(x['index']-x[k]).to_numpy()
                pos,neg,p=sign_test(u)
                tests.append(dict(**info,ref=k,metric=metric,pos=pos,neg=neg,p=p,**interval(u,ii)))
    for a,c in zip(tests,adjust([q['p']for q in tests])):a['holm']=c
    tab(439,g+'_effects',tests);tab(439,g+'_performance',result)
    print(pd.DataFrame(result).query("metric=='auc'").pivot(index=['subset','phase','people','groups'],
                                             columns='model',values='estimate').round(4).to_string())


def check_training(m,z):
    out=[]
    for tag,use in [('clean',m.clean),('inclusive',np.ones(len(m),bool))]:
        good=(z['labels'].sum(1)==2)&(m.phase=='training')&~m.person.isin([1,6,8])
        ix=np.flatnonzero(good&use)
        if m.person[ix].nunique()<5:continue
        q=infer('bi2012',tag,m,z,ix);q['drop']='both_calibrations'
        out.append(q)
    d=pd.concat(out,ignore_index=True)
    d.to_csv(OUT/'bi2012_dedup.csv.gz',index=False)
    rows=[]
    for (tag,model),q in d.groupby(['tag','model']):
        for k in ['auc','recall']:
            t=q.groupby('person')[k].mean()
            rows.append(dict(tag=tag,model=model,people=len(t),groups=len(q),metric=k,
                        **interval(t.to_numpy(),idx(tag,[tag]*len(t),seed=439))))
    tab(439,'dedup',rows)


def run(g):
    OUT.mkdir(exist_ok=True)
    r,m,z=read(g)
    a=grouping(g,r,m,z)
    if g=='bi2012':check_training(m,z)
    outputs=[];prefix=[]
    for phase,v in a.groupby('phase'):
        duplicate=set(v[v.post.duplicated(False)|v.pre.duplicated(False)].person)
        if g=='bi2012'and phase=='training':assert duplicate=={6,8}
        people=set(v.person)-{1}-duplicate
        sub={'complete_groups':people}
        clean=set(v[v.clean==1].person)&people
        if clean!=people and len(clean)>=5:sub['clean_files']=clean
        for key,sel in sub.items():
            b=m.person.isin(sel)&(m.phase==phase)
            d=m[b].reset_index(drop=True)
            u={name:q[b]for name,q in z.items()}
            assert d.source.nunique()==d.person.nunique()>=5
            s=chronological_models(u,d,g)
            s['phase']=phase;s['subset']=key;outputs.append(s)
            t=prefixes(u['labels'],d)
            t.to_csv(OUT/(g+'_'+phase+'_'+key+'.csv.gz'),index=False)
            prefix.append(dict(g=g,phase=phase,subset=key,people=len(sel),removed_duplicate_sources=len(duplicate),
                         pairs=len(t),prefix1=(t.exact_prefix>=1).sum(),prefix2=(t.exact_prefix>=2).sum(),
                         prefix6=(t.exact_prefix>=6).sum(),max_prefix=t.exact_prefix.max(),
                         both_complete=t.complete_both.sum(),same=t.match_rows.sum(),matched_length=t.groups.sum()))
    v=pd.concat(outputs,ignore_index=True)
    v.to_csv(OUT/(g+'_scores.csv'),index=False)
    tab(439,g+'_prefix',prefix)
    summarize(g,v)
    print(pd.DataFrame(prefix).to_string(index=False))


if __name__=='__main__':
    for name in sys.argv[1:]:run(name)
