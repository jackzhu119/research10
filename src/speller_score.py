"""S585, S586. Command outcomes only after the predictions have been sealed."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from speller_blind import (PANEL, HEADS, PRIOR, OUT, ROOT, JOBS, NATIVE, OB, BASE,
                           tab, name, seal, codebook, MODES)
from openbmi_table import instruction
from speller_audit import aggregate,center,top,shuffled_prior,margins
from rest_compare import assess,holm
from erp_script_score import local_auc
from rotation_decomposition import save

DEST=BASE/'s585score'
CLOCK=['native','shared','independent','permuted']


def fair(x):
    return (x>1.e-10)+.5*(abs(x)<=1.e-10)


def clock(r,datum,head,book,y,k,prefix):
    ref=datum[head]
    for mode in CLOCK:
        b=datum[mode+'_'+head];v=datum[mode+'_covered']
        hit=top(aggregate(b,book,k),y)
        np.testing.assert_allclose(hit[~v],1./36)
        group=datum[mode+'_anonymous_'+head]
        ix=datum[mode+'_index']
        credit=np.full(len(y),1./36)
        ok=0;bound=0
        if len(ix):
            # Truth key is joined only after the anonymous scores exist.
            assert np.array_equal(ref.ravel()[ix],group)
            same=np.ptp(ix//60,axis=1)==0
            original=ix[same,0]//60
            assert len(set(original))==len(original)
            credit[original]=top(aggregate(group[same],book,k),y[original])
            ok=np.sum((ix[same]==original[:,None]*60+np.arange(60)).all(1))
            bound=int(same.sum())
        r.append(dict(**prefix,mode=mode,n=len(y),packets=int(v.sum()),packet_score=hit.mean(),
                      correctly_bound=int(((b==ref).all(1)&v).sum()),whole=int(len(ix)>0),
                      anon_bound=bound,anon_correct=ok,anon_score=credit.mean()))


def score(p,v):
    truth=instruction('test')
    key=name(OB,p,v,'test')
    book=codebook()
    with np.load(OUT/key)as z:d={k:z[k]for k in z.files}
    with np.load(NATIVE/'mapping'/key)as z:
        roles=z['source_order'].reshape(36,-1).astype(int)
        np.testing.assert_array_equal(book[:,truth].T,roles)
    results=[];clocks=[];tests=[];file_data={}
    for head in HEADS:
        x=d[head]
        for seq in range(1,6):
            k=12*seq
            u=aggregate(x,book,k)
            val=top(u,truth)
            info=dict(p=p,v=v,split='held'if p>2 else 'pilot',head=head,seq=seq)
            clock(clocks,d,head,book,truth,k,info)
            file_data[f'{head}_{seq}']=val
            ref=center(u)
            cm=top(ref,truth)
            a=margins(u,truth)
            # mean of all *other* commands gives the same ranking after centering
            loo=u-(u.sum(0)-u)/(len(u)-1)
            np.testing.assert_allclose(top(loo,truth),cm)
            for method in PRIOR:
                offset=d[method];stationary=offset.ndim==1
                prior=aggregate(offset,book,k)
                b=np.broadcast_to(prior,u.shape)
                direct=top(b,truth)
                adj=top(u+b,truth)if stationary else top(u,truth,prefer=b)
                event={}
                if seq==5:
                    eeg=local_auc(roles,x)
                    only=local_auc(roles,np.broadcast_to(offset,x.shape))
                    # Numeric rank sentinels implement fixed lexicographic order here.
                    add=x+offset if stationary else x+(1+np.ptp(x,axis=1,keepdims=True))*offset
                    gain=local_auc(roles,add)
                    event=dict(flash=eeg.mean(),flash_design=only.mean(),flash_joint=gain.mean(),
                               flash_delta=(gain-eeg).mean())
                r=adj-val
                results.append(dict(**info,model=method,EEG=val.mean(),design=direct.mean(),joint=adj.mean(),
                    delta=r.mean(),corrected=r.clip(min=0).sum(),damaged=(-r).clip(min=0).sum(),
                    n_up=int(sum(r>0)),n_down=int(sum(r<0)),n_tied=int(sum(r==0)),**event))
                file_data[f'{head}_{seq}_{method}']=adj
                # A single per-visit large offset is used for the ordinal controls.
                # Changes in its magnitude may change secondary interaction metrics.
                if not stationary:
                    b=b*(1+np.ptp(u))
                    np.testing.assert_allclose(top(u+b,truth),adj)
                joint=center(u+b);m=margins(u+b,truth)
                err=np.max(abs(joint-ref));dev=np.max(abs(a-m))
                check=top(joint,truth)
                changes=np.sum(fair(m)!=fair(a))
                extra={}
                if stationary:
                    np.testing.assert_allclose(joint,ref,atol=2.e-10)
                    np.testing.assert_allclose(a,m,atol=2.e-10)
                    np.testing.assert_array_equal(check,cm)
                    assert not changes
                    sim,rot=shuffled_prior(u,prior,truth)
                    extra=dict(mean_rotated_top=sim.mean(),rotated_design=rot.mean())
                tests.append(dict(**info,model=method,centered_EEG=cm.mean(),centered_joint=check.mean(),
                           assignment_EEG=fair(a).mean(),assignment_joint=fair(m).mean(),
                           distinct_pairs=len(m),changed_pairs=changes,changed_credit=np.sum(check!=cm),
                           center_err=err,contrast_err=dev,**extra))
    save(DEST/key,**file_data)
    return results,clocks,tests


def run():
    assert seal()==pd.read_csv(ROOT/'results/S585/blind.csv').iloc[0].to_dict()
    logs=[[],[],[]]
    for p,v in JOBS:
        for a,b in zip(logs,score(p,v)):a.extend(b)
    s,g,t=map(pd.DataFrame,logs)
    for key,d in [('command',s),('clocks',g),('neutral',t)]:
        d.to_csv(DEST/(key+'.csv'),index=False)
    effects=[];rows=[];checks=[];audit=[]
    s=s[s.split=='held']
    for (h,k,m),w in s.groupby(['head','seq','model']):
        info=dict(head=h,seq=k,model=m)
        x=w.groupby('p').mean(numeric_only=True)
        assert len(x)==52 and len(w)==104
        effect=assess(x.delta.to_numpy(),585)
        totals={c:w[c].sum()for c in ('corrected','damaged','n_up','n_down','n_tied')}
        means={c:w[c].mean()for c in ['EEG','design','joint','delta']}
        if k==5:means.update({c:w[c].mean()for c in w if c.startswith('flash')})
        rows.append(dict(**info,people=len(x),commands=len(w)*36,**means,**totals))
        effects.append(dict(**info,metric='choice',**effect))
        if k==5:
            effects.append(dict(**info,metric='flash',**assess(x.flash_delta.to_numpy(),585)))
    for (h,k,m),w in g[g.split=='held'].groupby(['head','seq','mode']):
        r=w.drop(columns=['p','v','seq']).sum(numeric_only=True).to_dict()
        for key in ('packet_score','anon_score'):r[key]=w[key].mean()
        checks.append(dict(head=h,seq=k,mode=m,**r))
    for (h,k,m),w in t[t.split=='held'].groupby(['head','seq','model']):
        r=w.drop(columns=['p','v','seq']).mean(numeric_only=True).to_dict()
        for key in ('center_err','contrast_err'):r[key]=w[key].max()
        for key in ('distinct_pairs','changed_pairs','changed_credit'):r[key]=int(w[key].sum())
        audit.append(dict(head=h,seq=k,model=m,**r))
    full=pd.DataFrame(logs[0])
    base=full[(full['head']=='shrink32')&(full.model=='personal')].copy()
    a=base.groupby(['v','seq'],as_index=False).agg(people=('p','nunique'),accuracy=('EEG','mean'),sd=('EEG','std'))
    a['article_final']=np.where(a.seq==5,np.where(a.v==1,.965,.969),np.nan)
    a['difference']=a.accuracy-a.article_final
    tab(585,'replication',a)
    tab(585,'commands',rows);tab(585,'clocks',checks)
    q=pd.DataFrame(effects)
    tab(585,'changes',q)
    z=q[(q['head']=='shrink32')&q.seq.isin([1,5])&q.model.isin(['personal','script'])&(q.metric=='choice')].copy()
    assert len(z)==4
    z['holm']=holm(z.p_sign)
    tab(585,'primary',z)
    tab(586,'offset_audit',audit)
    print(z.round(6).to_string(index=False))
    print(a[a.seq==5].to_string(index=False))


if __name__=='__main__':run()
