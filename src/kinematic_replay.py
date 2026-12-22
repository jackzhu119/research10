"""S274. Forward prediction from remote-only observations, tracked over full passes."""
import sys
from pathlib import Path
import numpy as np,pandas as pd
from kinematic_votes import SENSORS,ROOT
from kinematic_pre import corrected
from replay_permanent import assignments,mixed
from choice_logit import tie_score
TARGETS=('timing','direction','joint')

def weights(channel,votes):
    """Direction and timing likelihoods at the received votes, never the labels."""
    n=len(votes)
    if votes.shape!=(n,2,240) or channel.shape!=(n,2,4,4):raise ValueError
    if (votes<0).any() or (votes>=4).any() or (channel<=0).any():raise ValueError
    np.testing.assert_allclose(channel.sum(-1),1.)
    return [channel[np.arange(n)[:,None],j,:,votes[:,j]].reshape(n,5,3,16,4)for j in range(2)]

def products(q,d):
    return (q[...,None]*d[...,None,:]).reshape(-1,q.shape[-3],16,16)

def model(q,d,fresh=False):
    """All forecasts from measurements alone. Return distributions by person."""
    n=len(q)
    if fresh:
        q=q[:,:,:1].transpose(0,2,1,3,4);d=d[:,:,:1].transpose(0,2,1,3,4)
    h=products(q,d)
    replay=assignments(h);redraw=assignments(h,rule='redraw')
    a={'replay':replay,'redraw':redraw,'slots':assignments(h,rule='slots'),
       'phase':assignments(h,rule='phase')}
    p,v,f=mixed(replay,redraw)
    a['mixture']=(p,v)
    a['uniform']=(np.full_like(h,1/16),np.log(h.mean(-1)))
    if not fresh:
        for k,u,z,ax in [('timing_only',q,np.ones_like(d),-2),('direction_only',np.ones_like(q),d,-1)]:
            g=products(u,z)
            s=assignments(g)
            np.testing.assert_allclose(s[0].reshape(*g.shape[:-1],4,4).sum(ax),.25,atol=1.e-12,rtol=0.)
            a[k]=s
    r={}
    for k,(p,v) in a.items():
        if k not in ['timing_only','direction_only']:
            np.testing.assert_allclose(np.log((p*h).sum(-1)),v,rtol=1.e-11,atol=1.e-12)
        np.testing.assert_allclose(p.sum(-1),1.,atol=1.e-12,rtol=0.)
        if np.min(p)<=0:raise ArithmeticError
        r[k]=(p.reshape(n,-1,*p.shape[1:]),v.reshape(n,-1,*v.shape[1:]))
    return r,f.reshape(n,-1,*f.shape[1:])

def scores(p,labels):
    """Trial scores in bits relative to marginally uniform commands."""
    a=p.reshape(*p.shape[:-1],4,4)
    for name,t,v in zip(TARGETS,[a.sum(-1),a.sum(-2),p],[labels//4,labels%4,labels]):
        k=np.take_along_axis(t,v[...,None],-1)[...,0]
        yield name,(tie_score(t,v),np.log2(k*t.shape[-1]),(t*t).sum(-1)-2*k+1.)

def assess(pred,alpha,y,sensor,fresh):
    n=len(y);m=y.shape[2]
    if y.shape!=(n,1 if fresh else 5,5 if fresh else 3,16):raise ValueError
    for name,(p,v) in pred.items():
        for target,(ok,gain,loss)in scores(p,y):
            for i in range(n):
                for rep in list(range(m))+['later','complete']:
                    z=slice(1,None)if rep=='later'else slice(None)if rep=='complete'else slice(rep,rep+1)
                    j=(i,slice(None),z)
                    is_full=name not in ('direction_only','timing_only')
                    yield dict(person=i+1,sensor=sensor,stream='fresh'if fresh else 'native',
                      method=name,target=target,visit=str(rep+1)if isinstance(rep,int)else rep,
                      n=ok[j].size,accuracy=ok[j].mean(),bits=gain[j].mean(),brier=loss[j].mean(),
                      vote_bits=(-v[j].mean()/np.log(2)if is_full else np.nan),
                      mix_replay=alpha[j].mean()if name=='mixture'else np.nan)

def report(w,base,r):
    d=base/'s274';out=ROOT/'results/S274';out.mkdir(exist_ok=True)
    w.to_csv(d/'people.csv',index=False)
    col=['sensor','stream','visit','target','method']
    rows=w.groupby(col)
    z=rows[['accuracy','bits','brier','vote_bits','mix_replay']].mean()
    z['people']=rows.person.nunique();z['N']=rows.n.sum();z['min_bits']=rows.bits.min()
    z['max_bits']=rows.bits.max();z['pos']=rows.bits.apply(lambda y:(y>1.e-12).sum())
    z.to_csv(out/'forecasts.csv')
    s=w[(w.stream=='native')&(w.visit=='later')&(w.sensor=='scalp')]
    ch={}
    for k in ('joint','direction'):
        a=s[s.target==k].pivot(index='person',columns='method',values='bits')
        for h in ('uniform','redraw','slots'):
            ch[k+' replay minus '+h]=a.replay-a[h]
    assert len(ch)==6 and all(len(x)==20 and x.notna().all()for x in ch.values())
    result=corrected(ch);result.to_csv(out/'tests.csv',index=False)
    current=[]
    for i,key in enumerate(SENSORS):
        for j,phase in enumerate(['early','held']):
            a=r[phase][:,i]==r['labels'][:,:,j*240:(j+1)*240]
            for name,x in zip(TARGETS,[a[:,0],a[:,1],a.all(1)]):
                b=x.mean(-1)
                current.append(dict(sensor=key,phase=phase,target=name,n=x.size,accuracy=b.mean(),minimum=b.min(),maximum=b.max()))
    pd.DataFrame(current).to_csv(out/'votes.csv',index=False)
    pd.DataFrame([dict(people=len(r['gaps']),outward_visits=r['labels'].shape[0]*480,
        held=r['held'].shape[0]*240,fs=500,minimum_past_end_to_next_cue_ticks=r['gaps'][:,0].min()-1000,
        minimum_past_end_to_next_target_ticks=r['gaps'][:,1].min()-1000)]).to_csv(out/'sample.csv',index=False)
    print(result[['test','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(7).to_string(index=False))
    u=z.reset_index()
    print(u[(u.sensor=='scalp')&(u.visit=='later')].drop(columns=['people','N','visit']).round(4).to_string(index=False))
    print(u[(u.visit=='later')&(u.method=='replay')&(u.stream=='native')].round(4).to_string(index=False))
def main(base):
    d=base/'s274'
    with np.load(d/'votes.npz')as f:r=dict(f)
    assert list(r['sensors'])==SENSORS
    y=r['labels'][:,:,240:]
    full=(4*y[:,0]+y[:,1]).reshape(len(y),5,3,16)
    rows=[]
    for i,key in enumerate(SENSORS):
        a,b=weights(r['channels'][:,i],r['held'][:,i])
        for fresh in [False,True]:
            pred,f=model(a,b,fresh)
            truth=full[:,:,0][:,None]if fresh else full
            rows.extend(assess(pred,f,truth,key,fresh))
            np.savez_compressed(d/(key+('_fresh'if fresh else '_native')+'.npz'),truth=truth,alpha=f,
                      **{k:p for k,(p,h)in pred.items()},**{k+'_log':h for k,(p,h)in pred.items()})
    report(pd.DataFrame(rows),base,r)
if __name__=='__main__':main(Path(sys.argv[1]))
