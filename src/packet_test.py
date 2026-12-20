"""Conditional packet randomization and local update algebra, S30."""
import sys,subprocess,ctypes,tempfile
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from identify import stieger,forenzo,ROOT
from terminal_order import MODELS,reference_moments
from endpoints import edges
from stats_common import describe,holm

DRAW=4096

@lru_cache(1)
def binary():
    with tempfile.TemporaryDirectory() as root:
        f=Path(root)/'packet.so'
        subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared','-Wall',str(Path(__file__).with_name('packet.cpp')),'-o',str(f)],check=True)
        lib=ctypes.CDLL(str(f))
    fn=lib.packet
    i=np.ctypeslib.ndpointer(dtype='int32',flags='C_CONTIGUOUS')
    d=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
    fn.argtypes=[ctypes.c_int]*3+[i,i,i,d,i,d,i];fn.restype=ctypes.c_int
    return fn

def block_source(item):
    meta,x,y,u,start,ncal,maps=item
    assert ncal==25 and len(y)==start+50
    use=maps.index('sum' if meta['task']=='MIOSA' else meta['task'])
    packets=[a[:,use,:] for a in x]
    return meta,packets,y.astype(int),u.astype(int),start,len(maps)>1

def indicator(y,u):
    return np.where((u>0)&((u<=2)!=(y<=2)),np.where(u%2,1,-1),0)

def values(z,y,eligible):
    top=np.abs(z).argmax(axis=1)
    assert np.all(np.ptp(np.abs(z),axis=1)>0)
    pred=1+2*top+(z[np.arange(len(y)),top]<0)
    return indicator(y,pred*eligible),pred

def summary(y,w):
    n=np.bincount(y,minlength=5)
    total=np.bincount(y,weights=w,minlength=5)
    nz=np.bincount(y,weights=abs(w),minlength=5)
    i=np.where((y[1:]<=2)==(y[:-1]<=2))[0];j=i+1
    a=y[i];b=y[j];repeat=(a==b)
    off=(a<=2).astype(int)
    prod=w[i]*w[j]
    num=total[a]*total[b]-repeat*nz[a]
    expected=num/(n[a]*(n[b]-repeat))
    direction=(prod!=0)*num/np.maximum(nz[a]*(nz[b]-repeat),1)
    return i,j,off,dict(actual=prod,k=prod-expected,fixed=prod-direction,joint=abs(prod))

def states(raw,y,start,own):
    length=np.array([len(z) for z in raw])
    source=np.concatenate(raw)[:,None,:]
    m,h=reference_moments(length,y,source,start)
    use=MODELS.index('own' if own else 'H')
    return m[:,use],h[:,use]

def permutations(y,rng,draws):
    k=np.tile(np.arange(25,dtype=np.int32),(draws+1,1))
    for c in range(1,5):
        ix=np.flatnonzero(y==c)
        if len(ix)>1:k[1:,ix]=rng.permuted(k[1:,ix],axis=1)
    return k

def simulate(raw,y,u,start,own,rng,draws):
    assert len(y)==start+25 and len(y)<=75
    perms=permutations(y[start:],rng,draws)
    n=np.array(list(map(len,raw)),dtype=np.int32)
    prefix=np.zeros((len(raw),152,4))
    for i,a in enumerate(raw):
        prefix[i,1:len(a)+1]=np.c_[a,a*a].cumsum(axis=0)
    out=np.zeros((draws+1,3,2));sample=np.empty((2,3,25),np.int32)
    status=binary()(start,int(own),draws+1,(y-1).astype(np.int32),n,(u!=0).astype(np.int32),prefix,perms,out,sample)
    assert status==0
    # Independent reconstruction of every observed stream and one draw per stream.
    m,s=states(raw,y,start,own)
    current=y[start:]
    for idx,perm in enumerate(perms[:2]):
        take=np.r_[np.arange(start),perm+start]
        packets=[raw[i] for i in take]
        assert np.array_equal(y[take],y)
        val=np.stack([a.mean(0) for a in packets[start:]])
        reached=u[start:][perm]!=0
        n0,s0=states(packets,y,start,own)
        for j,(mu,sd) in enumerate([(n0,s0),(m,s),(m[:1],s[:1])]):
            w,_=values((val-mu)/sd,current,reached)
            np.testing.assert_array_equal(sample[idx,j],w)
            _,_,axis,stat=summary(current,w)
            np.testing.assert_allclose(np.bincount(axis,stat['k'],minlength=2),out[idx,j],rtol=0,atol=1e-12)
    return out[1:],m,s

def local(raw,cmd,u,start,m,s,own):
    y=cmd[start:];edge=u[start:];v=raw[start:]
    dur=np.array(list(map(len,v)))
    z=np.stack([x.mean(0) for x in v])
    w=indicator(y,edge)
    live,pred=values((z-m)/s,y,edge!=0)
    frozen,_=values((z-m[:1])/s[:1],y,edge!=0)
    i,j,d,original=summary(y,w)
    rec=summary(y,live)[3];flat=summary(y,frozen)[3]
    measured=summary(y,w*(dur<151))[3]
    blind=summary(y,indicator(y,pred*(dur<151)))[3]
    skipped,_=values((z[j]-m[i])/s[i],y[j],edge[j]!=0)
    before=np.sign(z[j,d]-m[i,d]);after=np.sign(z[j,d]-m[j,d])
    new=live[j];old=skipped
    delta=w[i]*(new-old)
    signs=w[i]*(after-before)*(abs(new)+abs(old))/2
    exposed=w[i]*(abs(new)-abs(old))*(after+before)/2
    change=w[i]*(m[j,d]-m[i,d])/s[i,d]
    np.testing.assert_allclose(delta,signs+exposed,atol=0,rtol=0)
    protected=np.ones(len(i),bool) if own else d==0
    assert np.all(before[protected]==after[protected]) and np.all(change[protected]==0)
    if not own:assert np.all(new[protected]==old[protected])
    pairs=pd.DataFrame(dict(axis=d,observed=original['k'],live=rec['k'],frozen=flat['k'],sign_observed=original['fixed'],
                sign_live=rec['fixed'],sign_frozen=flat['fixed'],exposure=original['joint'],
                censor_observed=measured['k'],censor_live=blind['k'],agreement=delta,sign_term=signs,
                competition=exposed,reference_shift=change,previous_off=abs(w[i]),changed=(old!=new).astype(float)))
    pairs['residual']=pairs.observed-pairs.live
    pairs['live_minus_frozen']=pairs.live-pairs.frozen
    return pairs,dict(reached=int((edge!=0).sum()),matched=int((edge==pred).sum()),timeouts=int((edge==0).sum()),
                 cap_reached=int(((dur==151)&(edge>0)).sum()),early_timeout=int(((dur<151)&(edge==0)).sum())),(y,edge)

def verify_native(rows,got):
    d=pd.concat(rows,ignore_index=True)
    v=edges(d)
    for name,col in [('x',0),('y',1)]:
        a=v[v.axis==name].groupby('person')[['K','K_fixed']].sum()
        b=got[got.axis==col].groupby('person')[['observed','sign_observed']].sum()
        assert a.index.equals(b.index)
        np.testing.assert_allclose(a.values,b.values,rtol=0,atol=1e-10)

def reduction(label,packets,rng,draws):
    pairs=[];support=[];s12=[];draws_by={};count=0
    for item in packets:
        meta,raw,y,u,start,own=block_source(item)
        p=meta['person'];task=meta['task']
        draw=draws_by.setdefault((p,task),np.zeros((draws,3,2)))
        for run,cut in enumerate((start,start+25),2):
            count+=1
            args=raw[:cut+25],y[:cut+25],u[:cut+25],cut
            sample,m,s=simulate(*args,own,rng,draws)
            draw+=sample
            a,tot,(cmd,edge)=local(*args,m,s,own)
            pairs.append(a.assign(person=p,task=task))
            support.append(dict(person=p,task=task,**tot))
            s12.append(pd.DataFrame(dict(cohort=label,person=p,session=meta['visit'],task=task,run=count,native_run=run,
                                         slot=np.arange(1,26),Y=cmd,U=edge,continuous=True)))
        if count%400==0:print('processed',label,count,flush=True)
    d=pd.concat(pairs,ignore_index=True)
    verify_native(s12,d)
    return d,pd.DataFrame(support),draws_by

def finish(label,d,tot,draws_by):
    results=[];random=[];support=[]
    for task in ['all']+(sorted(d.task.unique()) if label=='Forenzo' else []):
        b=d if task=='all' else d[d.task==task]
        h=tot if task=='all' else tot[tot.task==task]
        for title,ii in [('all',[0,1]),('x',[0]),('y',[1])]:
            a=b[b.axis.isin(ii)].drop(columns=['axis','task'])
            n=a.groupby('person').size()
            estimates=a.groupby('person').mean()
            # Signed response, K and exposure in units per 100 eligible pairs.
            # Mean shift is standardized per opportunity, without a factor of 100.
            estimates.loc[:,estimates.columns!='reference_shift']*=100.
            mc=[]
            for p in estimates.index:
                x=sum(v for (pid,t),v in draws_by.items() if p==pid and (t==task or task=='all'))
                mc.append(100*x[:,:,ii].sum(axis=2)/n[p])
            mc=np.stack(mc)
            assert mc.shape[0]==len(estimates)
            for idx,kind in enumerate(['dynamic','schedule','static']):
                z=mc[:,:,idx].mean(0)
                orig=estimates['frozen' if kind=='static' else 'live'].mean()
                estimates['perm_'+kind]=mc[:,:,idx].mean(1)
                random.append(dict(cohort=label,task=task,axis=title,kind=kind,people=len(n),draws=len(z),reference=orig,
                    mean=z.mean(),sd=z.std(ddof=1),mc_se=z.std(ddof=1)/np.sqrt(len(z)),low=np.quantile(z,.025),high=np.quantile(z,.975),
                    upper=(1+sum(z>=orig))/(len(z)+1),lower=(1+sum(z<=orig))/(len(z)+1)))
            estimates['chronology']=estimates.live-estimates.perm_dynamic
            estimates['coupling']=estimates.chronology-estimates.frozen
            estimates['update_vs_schedule']=estimates.perm_dynamic-estimates.perm_schedule
            for k in estimates:
                primary=task=='all' and ((label in ('later','Forenzo') and title=='all' and k in ('chronology','live_minus_frozen'))
                    or (label=='later' and title=='y' and k in ('agreement','reference_shift')))
                results.append(dict(cohort=label,task=task,axis=title,metric=k,primary=primary,**describe(estimates[k])))
            support.append(dict(cohort=label,task=task,axis=title,people=len(estimates),runs=len(h),pairs=len(a),prior_off=int(a.previous_off.sum()),
                      jointly_off=int(a.exposure.sum()),**h.drop(columns=['person','task']).sum().to_dict()))
    return results,random,support

def run(base,out):
    estim=[];sim=[];tot=[]
    for j,(label,stream) in enumerate([('later',stieger(base,range(5,12))),('early',stieger(base,range(1,5))),
                                      ('Forenzo',forenzo(base,ROOT/'results/S27/source.csv'))]):
        raw=reduction(label,stream,np.random.default_rng(12202026+j),DRAW)
        a,b,c=finish(label,*raw)
        estim+=a;sim+=b;tot+=c
    x=pd.DataFrame(estim);z=pd.DataFrame(sim)
    assert x.primary.sum()==6
    x.loc[x.primary,'holm']=holm(x.loc[x.primary,'p'])
    out.mkdir(exist_ok=True,parents=True)
    x.to_csv(out/'estimates.csv',index=False);z.to_csv(out/'permutation.csv',index=False)
    pd.DataFrame(tot).to_csv(out/'coverage.csv',index=False)
    print(x[x.primary][['cohort','axis','metric','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))
    sel=x[(x.task=='all')&x.metric.isin(['observed','live','frozen','perm_dynamic','perm_schedule','chronology','agreement','competition','sign_term','reference_shift'])]
    print(sel.pivot(index=['cohort','axis'],columns='metric',values='estimate').round(4).to_string())
    static=z[z.kind=='static']
    assert (abs(static['mean'])<=6*static.mc_se).all()
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
