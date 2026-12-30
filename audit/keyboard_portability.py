"""S640. Frozen all-key protocol audit, independent of target values and EEG."""
from hashlib import sha256
import sys
import pandas as pd
import numpy as np
from keyboard_join import verify as verify_637,PLAN,files,join,PILOT,VIEW,save,digest,ROOT,BASE,tab
from keyboard_windows import GUARD
from display_audit import screen,measure
from fold_expectation import audit as assess
from vote_forecast import fingerprint

RISK=BASE/'s640risk'
CHECKED=BASE/'s640scores'
OLD=BASE/'s621blind'
COUNT_FIELDS='rows commands equal_size_commands split_commands split_groups crossed_overlaps exposed_rows noncomparables mean_pairs'.split()
RATES='forced_mean forced_min forced_max unique_key_given_training key_credit_given_training'.split()


def prior():
    assert fingerprint()==pd.read_csv(ROOT/'results/S621/seal.csv').iloc[0].to_dict()
    u=pd.read_csv(OLD/'checks.csv',usecols=['panel','key','j','digest','person'])
    assert len(u)==5324 and u.panel.nunique()==9 and u.key.nunique()==326
    for name,g in u.groupby('key',sort=True):
        assert g.panel.nunique()==1 and g.person.nunique()==1
        label=g.panel.iloc[0]
        p=BASE/('s601out/packs'if label in ('Lee','cb','comb','rc')else's602view/packets')/(name+'.npz')
        with np.load(p,allow_pickle=False)as z:x=z['table'][-len(g):]
        g=g.sort_values('j')
        np.testing.assert_array_equal(g.j,np.arange(len(x)))
        for d,h in zip(x,g.digest):
            assert sha256(d.astype('u1').tobytes()).hexdigest()==h
        yield label,name,g.person.iloc[0],x


def current():
    for s in PILOT:
        for job in files(s):
            if job[1]!=PILOT[s]:yield job


def summarise(source,s,key,i,x,fold,t=None):
    n,w,k=x.shape
    d=dict(design=x.reshape(n*w,k),command=np.repeat(np.arange(n),w),fold=fold)
    if t is not None:
        d['onset']=t
        width={'eye':600,'won':308}[s]
    else:width=None
    report,f=screen(d,width)
    b=dict(source=source,panel=s,key=key,person=i,groups=report['components'],
           allocated=int(f is not None),options=k)
    proposed=report['proposed']
    if f is None:
        assert t is None
        # Only the analytic whole-command calculation. Never issue these IDs.
        g=d['command']
        proposed=measure(d['design'],g,g,None,g)
    for condition,q in [('row',report['existing']),('command',proposed)]:
        assert q['rows']==n*w
        if condition=='command':
            assert q['split_groups']==0 and q['split_commands']==0
            if t is not None:
                assert q['exposed_rows']==q['crossed_overlaps']==0
                assert q['auc_optimal']==.5 and q['forced_mean']==0
        q={h:v for h,v in q.items()if h!='sizes'}
        yield dict(**b,condition=condition,**{h:v for h,v in q.items()if h!='options'}),f


def design_only(s,k):
    with np.load(VIEW[s]/'input'/k,allow_pickle=False)as z:
        return z['design'][~z['train']]


def seal(write=False):
    paths=[RISK/'report.csv']+[RISK/join(*j)for j in current()]
    row=digest(paths)
    assert row['files']==247
    if write:tab(640,'seal',[row])
    else:assert row==pd.read_csv(ROOT/'results/S640/seal.csv').iloc[0].to_dict()


def forecast():
    verify_637()
    RISK.mkdir(exist_ok=True)
    report=[]
    for job in current():
        s,i,v=job;key=join(*job);x=design_only(s,key)
        n,w,k=x.shape
        with np.load(PLAN/key)as z:f=z['fold']
        with np.load(GUARD/'timing'/key)as z:t=z['tick'].ravel()
        for rec,p in summarise('fixed',s,key,i,x,f,t):report.append(rec)
        rows=[assess(a,h)[1]for a,h in zip(x,f.reshape(n,w))]
        save(RISK/key,fold=p,**{h:np.stack([j[h]for j in rows])for h in rows[0]})
    print('fixed',len(report)//2,flush=True)
    rng=np.random.default_rng(640)
    for s,key,i,x in prior():
        f=rng.permutation(x.shape[0]*x.shape[1])%5
        for rec,_ in summarise('previous',s,key,i,x,f):report.append(rec)
    print('all',len(report)//2,flush=True)
    df=pd.DataFrame(report)
    assert len(df)==2*(246+326)
    check=pd.read_csv(ROOT/'results/S626/split.csv').query('group=="held" and fold=="rows"').set_index('study')
    for s,g in df[(df.source=='fixed')&(df.condition=='row')].groupby('panel'):
        for left,right in [('rows','rows'),('commands','commands'),('crossed_overlaps','crossing'),('exposed_rows','leaked')]:
            assert g[left].sum()==check.loc[s,right],(s,left,g[left].sum(),check.loc[s,right])
    df.to_csv(RISK/'report.csv',index=False)
    seal(True)


def pools(df):
    records=[]
    for (source,s,c),g in df.groupby(['source','panel','condition']):
        n=g.rows.sum()
        d=dict(source=source,panel=s,condition=c,files=len(g),people=g.person.nunique(),
               exportable_files=g.allocated.sum(),components=g.groups.sum(),
               min_options=g.options.min(),max_options=g.options.max(),
               **{h:g[h].sum(min_count=1)for h in COUNT_FIELDS},
               **{h:(g[h]*g.rows).sum()/n for h in RATES})
        for h in ('auc_optimal','auc_forced'):
            ok=g.mean_pairs>0
            assert g[h][ok].notna().all()
            d[h]=np.average(g[h][ok],weights=g.mean_pairs[ok])if ok.any()else None
        records.append(d)
    return records

def score():
    seal()
    CHECKED.mkdir(exist_ok=True)
    df=pd.read_csv(RISK/'report.csv')
    rows=pools(df)
    tab(640,'portability',rows)
    for u in rows:
        if u['condition']=='command':
            assert u['exportable_files']==u['files']or u['source']=='previous'
        if u['equal_size_commands']==u['commands']and u['condition']=='command':
            assert u['auc_optimal']==.5
    truth=[];values=[];diagnostics=[]
    for job in current():
        s,i,v=job;key=join(*job);a=design_only(s,key)
        n,w,k=a.shape
        with np.load(VIEW[s]/'scoring'/key)as q:y=q['answer']
        assert y.shape==(n,)and y.min()>=0 and y.max()<k
        with np.load(RISK/key)as z:
            assert all(len(np.unique(f))==1 for f in z['fold'].reshape(n,w))
            mat={h:z[h]for h in z.files if h!='fold'}
        b=dict(panel=s,person=i,visit=v,command=np.arange(n),rows=w)
        truth.append(pd.DataFrame(dict(**b,**{h:d[np.arange(n),y]for h,d in mat.items()})))
        values.append(pd.DataFrame(dict(**b,**{h:d.mean(1)for h,d in mat.items()})))
    prev=pd.read_csv(ROOT/'results/S637/levels.csv').query('group=="held" and access=="given" and method=="code"').set_index('study')
    pred=pd.concat(values,ignore_index=True)
    emp=pd.concat(truth,ignore_index=True)
    for label,d in [('uniform',pred),('observed',emp)]:
        d.to_csv(CHECKED/(label+'.csv'),index=False)
        g=d.groupby(['panel','person'])[['rows',*mat]].sum().reset_index()
        assert (g.pairs>0).all()
        g['auc_optimal_rule']=g.twice/(2*g.pairs)
        g['auc_forced']=g.twice_forced/(2*g.pairs)
        g['coverage']=g.forced/g.rows
        g['identifiable']=g.unique_key/g.rows
        for s,q in g.groupby('panel'):
            r=dict(panel=s,type=label,people=len(q),rows=q.rows.sum(),forced=q.forced.sum(),
                pairs=q.pairs.sum(),commands_without_pairs=((d.panel==s)&(d.pairs==0)).sum(),
                **q[['auc_optimal_rule','auc_forced','coverage','identifiable']].mean().to_dict())
            if label=='observed':
                for h,z in [('auc_forced','auc_forced'),('coverage','coverage'),('identifiable','unique_key')]:
                    np.testing.assert_allclose(r[h],prev.loc[s,z],atol=1e-10,rtol=0)
            diagnostics.append(r)
        if label=='uniform':u=g.copy()
        else:
            assert g[['panel','person','rows']].equals(u[['panel','person','rows']])
            errors=[]
            for s,p in g.groupby('panel'):
                for h in ('auc_optimal_rule','auc_forced','coverage','identifiable'):
                    z=p[h]-u.loc[p.index,h]
                    errors.append(dict(panel=s,measure=h,people=len(p),mean_gap=z.mean(),mae=z.abs().mean(),max_abs=z.abs().max()))
            tab(640,'gaps',errors)
    tab(640,'calibration',diagnostics)
    print(pd.DataFrame(diagnostics).round(6).to_string(index=False))


if __name__=='__main__':
    {'forecast':forecast,'score':score}[sys.argv[1]]()
