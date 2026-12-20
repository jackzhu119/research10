"""S24. Independent prefix indexing of observed feedback clocks.
An axis name always refers to the physical coordinate, not the target codes
in a software manual. Only data strictly before each event enter references.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import json,sys
from stats_common import describe,holm
from null_projection import split
from softmax import Logistic,metrics
from reconstruct import FIRST
from stieger_eeg import digest
from target_routes import References

def read(base,p,v):
    f=f'V{v:02d}/S{p:02d}.npz'
    with np.load(base/'knots'/f) as z,np.load(base/'spectral'/f) as a:
        k=a['keys'];mask=k[:,1]==3
        np.testing.assert_array_equal(k,z['keys'])
        amp=np.sqrt(a['power'][mask,1-FIRST:])
        vel=np.diff(z['points'][mask],axis=1)*4095
    x=np.stack([amp[:,:,1]-amp[:,:,0],-amp.sum(2)],axis=2)
    assert len(x)==150 and x.shape==vel.shape
    return k[mask],x,vel

def past(k,x):
    duration=k[:,6]//40
    assert np.all(duration*40==k[:,6])
    assert np.all(np.isfinite(x[np.arange(x.shape[1])<duration[:,None]]))
    stream=np.repeat(np.arange(75),duration)
    stop=np.r_[0,np.cumsum(duration)]
    raw=x[np.arange(x.shape[1])<duration[:,None]]
    seq=k[stream,4]
    hist=[np.flatnonzero(seq==i) for i in range(1,5)]
    means=np.empty((50,4,2));scales=np.empty_like(means)
    weights=np.zeros((50,75))
    for i in range(25,75):
        cuts=[h[h<stop[i]][-750:] for h in hist]
        assert all(len(z) for z in cuts) and max(max(z) for z in cuts)<stop[i]
        # Equal goal weights within each clock. H,V,F and P respectively.
        lower=np.arange(max(0,stop[i]-1500),stop[i])
        a=np.array([raw[z].mean(0) for z in cuts])
        b=np.array([(raw[z]**2).mean(0) for z in cuts])
        m=np.array([a[:2].mean(0),a[2:].mean(0),a.mean(0),raw[lower].mean(0)])
        ss=np.array([b[:2].mean(0),b[2:].mean(0),b.mean(0),(raw[lower]**2).mean(0)])
        means[i-25]=m
        scales[i-25]=np.sqrt(ss-m*m)
        for t,z in enumerate(cuts):
            # F-H on X. Negate for F-V on Y.
            weights[i-25]+=((-1 if t<2 else 1)*.25/len(z))*np.bincount(stream[z],minlength=75)
    assert np.all(scales>0) and np.isfinite(scales).all()
    np.testing.assert_allclose(weights.sum(1),0,atol=1e-12)
    assert np.all(np.triu(weights[:,25:])==0)
    return means,scales,weights
def verify_history(k,x,m,s):
    state=References()
    for i,r in enumerate(k):
        if i>=25:
            ref=state.snapshot()
            for j,key in enumerate(('A','O','F','P')):
                for d in (0,1):
                    z=1-j if j<2 and d==1 else j
                    np.testing.assert_allclose([m[i-25,z,d],s[i-25,z,d]],[ref[key][0][d],ref[key][1][d]],rtol=1e-10,atol=1e-10)
        state.observe(r[4],x[i,:r[6]//40])
def calib(x,y):
    ok=np.isfinite(x)&np.isfinite(y)
    mx=np.sum(np.where(ok,x,0),axis=1)/np.maximum(ok.sum(1),1)
    my=np.sum(np.where(ok,y,0),axis=1)/np.maximum(ok.sum(1),1)
    u=(x-mx[:,None])[ok];v=(y-my[:,None])[ok]
    return (u@v)/(u@u),np.std(x[ok])
def process(k,x,vel,p,v,block,check=False):
    assert np.all(np.diff(k[:,0])==1)
    assert np.all(np.unique(k[:,2],return_counts=True)[1]==25)
    m,s,w=past(k,x)
    if check:verify_history(k,x,m,s)
    trial=[];scale=[]
    for d,axis in enumerate('xy'):
        g,sd=calib(x[:25,:,d],vel[:25,:,d])
        fit=[]
        for j in range(50):
            i=j+25;step=np.arange(k[i,6]//40)
            ok=np.isfinite(vel[i,step,d])
            xv=x[i,step[ok],d];yv=vel[i,step[ok],d]
            assert np.isfinite(xv).all()
            ctr=xv-xv.mean() if len(xv) else xv
            yct=yv-yv.mean() if len(yv) else yv
            scales=np.r_[s[j,:,d],1.]
            fit.append([np.sum(ctr**2)/scales**2,np.sum(ctr*yct)/scales,np.full(5,yct@yct)])
            # All predictions before evaluation.
            diff=m[j,2,d]-m[j,d,d]
            e={}
            eligible=step[ok]<25
            if eligible.any():
                xbar=xv[eligible].mean();ybar=yv[eligible].mean()
                for l,key in enumerate(('H','V','F','P')):
                    pred=g*(xbar-m[j,l,d])
                    e[key]=(pred-ybar)**2
                    e[key+'s']=(pred*sd/s[j,l,d]-ybar)**2
            goal,end=k[i,4:6]
            prior,old=k[i-1,4:6]
            def sign(value):
                return int(value==2*d+1)-int(value==2*d+2)
            trial.append(dict(person=p,visit=v,block=block,ordinal=j//25,slot=j%25,axis=axis,
                              D=diff,Z=diff/sd,goal=goal,U=sign(end),requested=sign(goal)!=0,
                              target_sign=sign(goal),previous=prior,previous_sign=sign(prior),past_W=sign(old),**e))
        mats=np.asarray(fit)
        num,den=mats[:25,1].sum(0),mats[:25,0].sum(0)
        coefficient=num/den
        a,b,c=mats[25:].sum(0)
        loss=a*coefficient**2-2*b*coefficient+c
        assert np.all(loss>=0)
        scale.append(dict(person=p,visit=v,block=block,axis=axis,**dict(zip(['H','V','F','P','flat'],loss))))
    return trial,scale,w

def simulate(k,weights,rng,draws=512):
    # W=sign(z), independent z per trial. Unconditional estimator multiplies
    # by 2 for P(W_i != W_j)=1/2. Unrelated streams have zero expectation.
    y=k[25:,4]
    i,j=np.where(np.triu((y[:,None]==y[None,:])&(np.arange(50)[:,None]//25==np.arange(50)[None,:]//25),1))
    a=i+25;b=j+25
    z=rng.standard_normal((75,draws))
    outcome=np.sign(z)
    delta=weights[i]-weights[j]
    delta*=np.where(y[i]>2,1.,-1.)[:,None]
    earlier=delta[np.arange(len(i)),a]
    assert np.all(earlier<=0) and np.all(delta[np.arange(len(i)),b]==0)
    norm=np.linalg.norm(delta,axis=1)
    rho=np.divide(earlier,norm,out=np.zeros_like(norm),where=norm>0)
    expected=100*np.arcsin(rho)/np.pi
    rank=np.sign(outcome[a]-outcome[b])
    base=delta@z
    observed=100*np.sign(base)*rank
    # Remove only the compared innovation. With both counts zero, use a tie.
    masked=delta.copy();masked[np.arange(len(i)),a]=0
    masked_scores=100*np.sign(masked@z)*rank
    return {axis:(expected[test],observed[test],masked_scores[test]) for axis,test in [('x',y[i]>2),('y',y[i]<=2)]}

def gather(base,people,visits,simulate_null=False):
    trial=[];scale=[];sims=[];proof=[]
    rng=np.random.default_rng(12202026)
    for p in people:
        counts=dict(x=0,y=0);totals=dict(x=0,y=0)
        for v in visits:
            k,x,y=read(base,p,v)
            stamp=json.loads((base/f'central/V{v:02d}/S{p:02d}-audit.json').read_text())
            assert stamp['within']==stamp['within_equal']
            proof.append({r:stamp[r] for r in ['name','sha256_original','within','within_equal','across_equal_1000','max_abs_logpower_error']})
            for j in range(2):
                sl=slice(j*75,j*75+75)
                a,b,w=process(k[sl],x[sl],y[sl],p,v,j,check=(p==people[0]))
                trial+=a;scale+=b
                if simulate_null:
                    for d,(f,o,h) in simulate(k[sl],w,rng).items():
                        counts[d]+=len(f)
                        totals[d]+=np.stack([np.full(o.shape[1],f.sum()),o.sum(0),h.sum(0)])
        if simulate_null:
            sims.append([totals[d]/counts[d] for d in 'xy'])
    return pd.DataFrame(trial),pd.DataFrame(scale),np.asarray(sims),pd.DataFrame(proof)

def pairs(d,mode):
    common=['person','visit','axis','ordinal']
    if mode=='goal_control':
        a=d[d.requested];key='target_sign'
    else:
        a=d[~d.requested];common+=['goal'];key='U'
    if mode=='previous':
        a=a[(a.slot>0)&a.previous_sign.eq(0)];common+=['previous','past_W']
    if mode=='within':common+=['block']
    z=a[common+([] if 'block' in common else ['block'])+['D',key]]
    m=z.merge(z,on=common,suffixes=('','2'))
    if mode!='within':m=m[m.block!=m.block2]
    x=m[m[key]>m[key+'2']].copy()
    x['excess']=50*np.sign(x.D-x.D2)
    return x.groupby('person').excess.mean(),len(x)

def loss_compare(a,b):
    gains=[]
    for goal in [1,2,3,4]:
        train=a[~a.requested&a.goal.eq(goal)]
        test=b[~b.requested&b.goal.eq(goal)]
        if not len(test):continue
        u=train.U.to_numpy()+1;v=test.U.to_numpy()+1
        mod=Logistic().fit(train[['Z']].values,u)
        logp=mod.logprob(test[['Z']].values)
        prior=np.bincount(u,minlength=3)/len(u)
        ll=np.log(prior[v])
        r=test[['person','visit','axis']].copy()
        r['loss_gain']=logp[np.arange(len(v)),v]-ll
        r['baseline']=-ll;r['loss']=-logp[np.arange(len(v)),v]
        gains.append(r)
    return pd.concat(gains)
def analyze(train,b,scale,sims,proof,out):
    out.mkdir(exist_ok=True,parents=True)
    proof.to_csv(out/'source.csv',index=False)
    l=loss_compare(train,b)
    rows=[];perf=[]
    for ax,t in b.groupby('axis'):
        for scope,z in [('all',t),('active',t[t.requested]),('unrequested',t[~t.requested])]+[(f'v{v}',h) for v,h in t.groupby('visit')]+[('gain',scale[scale.axis==ax])]:
            q=z.groupby('person').sum(numeric_only=True)
            for m,alt in [('H','V'),('H','F'),('H','P'),('H','flat'),('Hs','Vs'),('Hs','Fs'),('Hs','Ps')]:
                if alt not in q or m not in q:continue
                for name,x in [('symmetric',100*(q[alt]-q[m])/(q[alt]+q[m])),('relative',100*(1-q[m]/q[alt]))]:
                    main=name=='symmetric' and m=='H' and ((scope=='all' and alt in ('V','F')) or (scope=='gain' and alt=='V'))
                    rows.append(dict(axis=ax,scope=scope,measure=name,contrast=m+'_vs_'+alt,primary=main,**describe(x)))
        a,n=pairs(t,'within');c,j=pairs(t,'across')
        gp=l[l.axis==ax].groupby('person').mean(numeric_only=True)
        for key,x,count,main in [('within',a,n,False),('across',c,j,False),('within_minus_across',a-c,None,True),
                         ('logloss_gain',gp.loss_gain,len(l[l.axis==ax]),True),
                         ('baseline_loss',gp.baseline,None,False),('with_history_loss',gp.loss,None,False)]:
            perf.append(dict(axis=ax,measure=key,count=count,primary=main,**describe(x)))
        for mode in ['goal_control','previous']:
            x,j=pairs(t,mode)
            if len(x)>1:perf.append(dict(axis=ax,measure=mode,count=j,primary=False,**describe(x)))
    for records,name,num in [(rows,'hardware',6),(perf,'sequence',4)]:
        tab=pd.DataFrame(records)
        assert tab.primary.sum()==num
        tab.loc[tab.primary,'holm']=holm(tab.loc[tab.primary,'p'])
        tab.to_csv(out/(name+'.csv'),index=False)
        print(name,tab[tab.primary|tab.get('measure').isin(['within','across'])].iloc[:,:9].round(6).to_string(index=False))
    sim=[]
    for d,axis in enumerate('xy'):
        exact,obs,masked=sims.mean(0)[d]
        sim.append(dict(axis=axis,draws=len(obs),analytical=exact.mean(),simulated=obs.mean(),mcse=obs.std(ddof=1)/np.sqrt(len(obs)),
                         masked=masked.mean(),masked_mcse=masked.std(ddof=1)/np.sqrt(len(masked))))
    pd.DataFrame(sim).to_csv(out/'null.csv',index=False)
    print(pd.DataFrame(sim).round(5).to_string(index=False))

if __name__=='__main__':
    base,out=map(Path,sys.argv[1:3])
    train=gather(base,split()[0],[5])[0]
    data,scale,null,proof=gather(base,split()[1],[8,9],True)
    analyze(train,data,scale,null,proof,out)
