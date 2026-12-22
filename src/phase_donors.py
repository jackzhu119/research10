"""S221. Exact leave-one-trial-out pair averages within observed runs."""
from pathlib import Path
import hashlib,sys,zipfile
import numpy as np
import pandas as pd
from signed_beta import score,records,checked,unit
from stats_common import describe,holm
from multisite_source import columns,sha
from pause_transfer import LEADS,extract,anatomical
from movement_source import verify
from physio_clock import edf

def donors(y,a,r):
    """For each recipient compare BA with a balanced or a matched *other* donor."""
    s=2*np.asarray(y,int)-1
    if set(s)!={1,-1} or len(s)!=len(a) or len(s)!=len(r):raise ValueError('groups')
    same=s[:,None]==s[None,:];other=~same
    np.fill_diagonal(same,False)
    if not same.any(axis=1).all() or not np.isfinite([a,r]).all():raise ValueError('no independent donor')
    w=same/same.sum(1,keepdims=True);z=other/other.sum(1,keepdims=True);b=(w+z)/2
    matrix=.5+.5*np.sign(s[:,None]*(a[:,None]+r[None,:]))
    choice=lambda x:.5+.5*np.sign(s*x)
    residual=lambda f:f-np.where(s==1,f[s==1].mean(),f[s==-1].mean())
    return dict(single=choice(a),neutral=(matrix*b).sum(1),matched=(matrix*w).sum(1),
        opposite=(matrix*z).sum(1),paired=np.diag(matrix),center=choice(a+b@r),
        centered_product=residual(a)*residual(r),self_tie=((a+r)==0).astype(float))

def physio(root,archive,dst):
    ledger=verify(archive,root/'physio128')
    groups={};pre={}
    with zipfile.ZipFile(archive) as files:
        for t,v in checked(root/'s149/inputs'):
            p=t.person
            for task in ['LR_ME','LR_MI']:
                sel=v['task']==task;ix=v['run'][sel];names='Physio'+task[-2:]
                groups[names,p]=ix
                r=[]
                for k in np.unique(ix):
                    q=sel&(v['run']==k)
                    name=f'S{p:03}R{k:02}.edf';f=zipfile.Path(files,f'files/S{p:03}/'+name)
                    assert hashlib.sha256(f.read_bytes()).hexdigest()==ledger.loc[name,'original']
                    x,l,c,_=edf(f);assert c.fs==160
                    z=np.flatnonzero(c.code>0)[:-1]
                    a=c.start[z]
                    np.testing.assert_array_equal(c.code[z]-1,v['past'][q])
                    np.testing.assert_array_equal(a,v['time'][q])
                    u=x[columns(l,LEADS)]
                    np.testing.assert_array_equal(extract(u,160,a)[0],v['contrast'][q])
                    assert a.min()>=160
                    r.append(anatomical(u[:,a[:,None]+np.arange(-160,0)].transpose(1,0,2),160)[:,0])
                labels=names,p
                pre[labels]=np.concatenate(r)
                np.savez_compressed(dst/f'{names}-{p:03}.npz',run=ix,pre=pre[labels])
    return groups,pre

def baselines(root):
    for t,v in checked(root/'s217'):
        if t.missing_time:continue
        yield 'Eye'+t.task,t.person,v['beta'][:,0]
    for t,v in checked(root/'pause148'):
        sel=(v['split']=='test')&(v['y']<2)&v['valid'][:,[1,2,3,5]].all(1)
        assert v['valid'][sel,0].all()
        ix=[v['sensors'].tolist().index(k) for k in ['LAP3','LAP4']]
        pre=np.diff(np.log(v['power'][sel,0,:,3][:,ix]),axis=1).ravel()
        yield 'HGD',t.person,pre

def collect(root,groups,pre):
    res=[];it=iter(baselines(root))
    for st,p,y,x,excluded in records(root):
        if st.startswith('Offset'):continue
        a,r,d=score(x).T
        if st.startswith('Physio'):
            g=groups[st,p];before=pre[st,p]
        elif st.startswith('Eye') or st=='HGD':
            study,i,before=next(it)
            assert (study,i)==(st,p)
            g=np.zeros(len(y),int)
        else:
            before=None;g=np.zeros(len(y),int)
        assert len(g)==len(y)
        for k in np.unique(g):
            sel=g==k;b=y[sel]
            m=donors(b,a[sel],r[sel])
            rev=donors(b,r[sel],a[sel])
            m.update({'rev_'+j:t for j,t in rev.items()})
            m['unbased']=.5+.5*np.sign((2*b-1)*r[sel])
            if before is not None:
                z=before[sel];sgn=2*b-1
                m['pre']=.5+.5*np.sign((a[sel]-z)*sgn)
                m['pre_late']=.5+.5*np.sign((z+r[sel])*sgn)
                m['pre_only']=.5+.5*np.sign(sgn*z)
            m.update(study=st,person=p,y=b,parity=1+np.arange(len(b))%2)
            res.append(pd.DataFrame(m))
    assert next(it,None) is None
    return pd.concat(res,ignore_index=True)
def balanced(f):
    return f.groupby(['study','person','y']).mean(numeric_only=True).groupby(['study','person']).mean()
def effects(t):
    out=[]
    for study,q in t.groupby('study'):
        tests=dict(neutral_minus_active=q.neutral-q.single,matched_minus_neutral=q.matched-q.neutral,
             paired_minus_matched=q.paired-q.matched,paired_minus_pre=q.paired-q.pre,center_minus_active=q.center-q.single,
             paired_minus_center=q.paired-q.center,rev_neutral_minus_late=q.rev_neutral-q.rev_single,
             rev_matched_minus_neutral=q.rev_matched-q.rev_neutral,rev_paired_minus_matched=q.paired-q.rev_matched,
             matched_minus_active=q.matched-q.single)
        for j,(k,x) in enumerate(tests.items()):
            if x.isna().all():continue
            if x.isna().any():raise ValueError('mixed support')
            tiny=int(((x!=0)&(abs(x)<1.e-13)).sum())
            out.append(dict(study=study,contrast=k,primary=j<4,roundoff_ties=tiny,
                 **describe(x.mask(abs(x)<1.e-13,0).to_numpy())))
    a=pd.DataFrame(out);i=a.primary;assert i.sum()==26
    for z in ['p','sign_p']:a.loc[i,'holm_'+z]=holm(a.loc[i,z])
    return a

def report(root,archive,dest):
    dst=root/'s221'
    for p in [dst,dest]:p.mkdir(exist_ok=True,parents=True)
    groups,pre=physio(root,archive,dst)
    a=collect(root,groups,pre);assert len(a)==17957
    t=balanced(a.drop(columns='parity'))
    prior=pd.read_csv(root/'s220/person.csv').pivot(index=['study','person'],columns='method',values='BA')
    np.testing.assert_allclose(t[['single','unbased','paired']],prior.loc[t.index,['active','late','difference']],atol=1.e-14,rtol=0)
    np.testing.assert_allclose(t.paired,t.rev_paired)
    np.testing.assert_allclose(t.matched,t.rev_matched)
    np.testing.assert_allclose(t.neutral,(t.matched+t.opposite)/2)
    a.to_csv(dst/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    t.to_csv(dst/'person.csv')
    s=t.groupby('study').mean().join(t.groupby('study').size().rename('people'))
    s.to_csv(dest/'means.csv')
    q=a[a.study.str.startswith('Physio')]
    # Average conditional on both hands present for this parity.
    v=q.groupby(['study','person','parity','y']).mean(numeric_only=True)
    v=v.groupby(['study','person','parity']).filter(lambda x:len(x)==2)
    u=v.groupby(['study','person','parity']).mean()
    u.groupby(['study','parity']).mean().join(u.groupby(['study','parity']).size().rename('people')).to_csv(dest/'parity.csv')
    test=effects(t);test.to_csv(dest/'effects.csv',index=False)
    print(s[['single','neutral','matched','paired','center','pre','pre_late','centered_product']].round(5).to_string())
    print(test[test.primary&test.contrast.isin(['paired_minus_matched','paired_minus_pre'])][['study','contrast','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(5).to_string(index=False))
if __name__=='__main__':report(*map(Path,sys.argv[1:]))
