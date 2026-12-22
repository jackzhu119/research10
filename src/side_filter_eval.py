from pathlib import Path
import sys
import pandas as pd,numpy as np
from concurrent.futures import ProcessPoolExecutor
from side_filter import filter_bank,erase_pairing,margins,channel,score
from cmt_schedule import ROOT
from thapa_history import corrected
SENSORS=['exact','gaze','hand','early','clean','binary75']
TARGETS=['side','speed']
def policy(x,k):
    if k=='exact':return x.s.to_numpy(),np.eye(2)
    if k=='binary75':return x.binary75.to_numpy(),np.array([[.75,.25],[.25,.75]])
    a=x[x.block<=4]
    return x[k].to_numpy()+1,channel(a.s.to_numpy(),a[k].to_numpy())
def row_scores(mat,label):
    out={}
    for k,p,y in zip(TARGETS,margins(mat,3),[label//3,label%3]):
        acc,ll=score(p,y)
        out[k+'_acc']=acc;out[k+'_nats']=ll
    return out
def run(args):
    pid,x,peers=args
    train=peers.reshape(-1,42)
    rows=[];reports=[];saved=[];diagnostic=[]
    for sensor in SENSORS:
        o,w=policy(x,sensor)
        s=x.s.to_numpy();held=x.block.to_numpy()>4
        v=np.where(o==1,0,o-1) if w.shape[1]==3 else 2*o-1
        assert np.isin(v,[-1,0,1]).all()
        reports.append(dict(person=pid,sensor=sensor,primary=x.primary.iloc[0],delta=np.abs(w[1]-w[0]).sum()/2,
           availability=np.mean(v[held]!=0),same_trial=.5+.5*np.mean((2*s[held]-1)*v[held]),clean_clock=(x.tag_go[held]>0).all()))
        for j in range(4,9):
            h=x.iloc[j*42:(j+1)*42];l=h.y.to_numpy();view=o[j*42:(j+1)*42]
            info=dict(person=pid,sensor=sensor,block=j+1,primary=h.primary.iloc[0],copied=np.any((train==l).all(1)),
               valid_tag=(h.tag_go>0).all())
            p,u,slot,diag=filter_bank(view,w,train)
            ps=filter_bank(view,w,peers[:,j,:])[0]
            rev=filter_bank(view,w,train[:,::-1])[0]
            if sensor=='exact':
                orbit=filter_bank(view,w,erase_pairing(train))[0]
                np.testing.assert_allclose(margins(orbit,3)[0],margins(p,3)[0],atol=1.e-11)
                np.testing.assert_allclose(margins(orbit,3)[1],1/3,atol=1.e-11)
                np.testing.assert_allclose(margins(u,3)[1],1/3,atol=1.e-11)
                supporters=(train//3==l[None,:]//3)
                prefix=np.vstack([np.ones(len(train),bool),np.logical_and.accumulate(supporters.T,0)])[:-1]
                span=np.einsum('ij,ijk->ik',prefix,np.eye(3)[train.T%3])
                assert np.all((span>0).sum(1)==diag[:,-1])
                same=prefix&np.all(train==l,1)
                details=dict(prefix_count=prefix.sum(1),own=same.sum(1),support=(span>0).sum(1),
                     success=span[np.arange(42),l%3]>0,first=np.arange(1,43))
                diagnostic.append(pd.DataFrame(dict(**info,**details)))
            vv=v[j*42:(j+1)*42]
            prev=-np.r_[0,vv.cumsum()[:-1]]
            a=.5+.5*np.sign(prev)*(2*(l//3)-1)
            saved.append(dict(**info,emission_gain=diag[:,1].sum(),past_sum=a.mean(),
                init=diag[0,0],final_mass=diag[-1,0],east=(prev>0).sum(),end_support=diag[-1,3]))
            for policy_name,mat in [('past',p),('urn',u),('prior',slot),('aligned',ps),('reverse',rev)]:
                z=row_scores(mat,l)
                rows.append(pd.DataFrame(dict(**info,method=policy_name,position=np.arange(1,43),**z)))
    return pd.concat(rows,ignore_index=True),pd.DataFrame(reports),pd.DataFrame(saved),pd.concat(diagnostic,ignore_index=True)
def main(base):
    out=ROOT/'results/S252';out.mkdir(exist_ok=True)
    d=base/'s252'
    x=pd.read_csv(d/'times.csv')
    rng=np.random.default_rng(252)
    x['binary75']=x.s.to_numpy()^(rng.random(len(x))>=.75).astype(int)
    v=x.y.to_numpy().reshape(34,9,42)
    with ProcessPoolExecutor(4)as pool:
        z=pool.map(run,[(k,g,np.delete(v,k-1,0))for k,g in x.groupby('person')])
        r,b,h,diag=[pd.concat(g,ignore_index=True)for g in zip(*z)]
    for name,m in [('predictions',r),('sensors',b),('bounds',h),('support',diag)]:m.to_csv(d/(name+'.csv'),index=False)
    t=b[b.primary].groupby('sensor').agg(people=('person','nunique'),tv=('delta','mean'),minimum=('delta','min'),
                              available=('availability','mean'),acc=('same_trial','mean'))
    t['past_sum']=h[h.primary].groupby('sensor').past_sum.mean()
    t['min_gain']=h.groupby('sensor').emission_gain.min()
    assert (t.min_gain>=-np.log(2)-1.e-10).all()
    t.to_csv(out/'sensors.csv');print(t.round(5).to_string())
    metrics=[k+'_'+g for k in TARGETS for g in ['acc','nats']]
    q=r[r.primary]
    ans=[]
    for name,v in [('primary',q),('all',r),('copied',q[q.copied]),('novel',q[~q.copied]),('positive_tag',q[q.valid_tag])]:
        k=['sensor','method']
        a=v.groupby(k+['person'])[metrics].mean().groupby(k).mean()
        a['people']=v.groupby(k).person.nunique();a['trials']=v.groupby(k).position.size()
        b=v.groupby(k)[metrics].mean()
        ans.append(a.join(b.add_prefix('trial_')).assign(group=name).reset_index())
    f=pd.concat(ans,ignore_index=True);f.to_csv(out/'history.csv',index=False)
    print(f[(f.group=='primary')&f.method.isin(['past','prior','urn','reverse'])].iloc[:,:8].round(6).to_string(index=False))
    print(f[f.method.eq('past') &f.group.isin(['copied','novel'])].iloc[:,:11].round(6).to_string(index=False))
    q.groupby(['sensor','method','copied','position'])[metrics].mean().to_csv(out/'position.csv')
    a=diag.assign(forced=diag.support.eq(1),correct=diag.support.eq(1)&diag.success,
               eligible=diag.support.gt(0),identified=diag.own.gt(0)&diag.prefix_count.eq(diag.own))
    a.groupby(['primary','copied','first'])[['eligible','forced','correct','identified']].sum().to_csv(out/'support.csv')
    print(a[a.primary].groupby('copied')[['eligible','forced','correct','identified']].sum().to_string())
    by=q.groupby(['person','sensor','method'])[metrics].mean()
    for m in ['nats','acc']:
        ch={}
        for sensor in SENSORS[:4]:
            for t in TARGETS:
                v=by.xs(sensor,level='sensor')[t+'_'+m].unstack()
                ch[sensor+'_'+t]=v.past-v.prior
        tests=corrected(ch)
        tests.to_csv(out/('tests_'+m+'.csv'),index=False)
        print(m,tests[['test','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(6).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
