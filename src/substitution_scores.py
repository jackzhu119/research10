"""S429. Replay just the interaction component of frozen S428 decisions."""
import sys
import numpy as np
import pandas as pd
from first_order import BASE,tab
from learn_composition import load,KEY,OUT as FIT
from clock_substitution import HOME
from appliance_eeg import idx,interval,hit
from composition_scores import sign_test
from rotation_decomposition import save

OUT=BASE/'s429out'


def means(test,pred):
    a=test.reset_index(drop=True).copy()
    keys=list(pred)
    a=pd.concat([a,pd.DataFrame(pred)],axis=1)
    b=a.loc[a.supported].groupby(KEY+['F'])[keys].mean()
    f=b.xs(True,level='F')
    n=b.xs(False,level='F').loc[f.index]
    assert np.all(np.isfinite(n))
    def collapse(t):
        return t.groupby(level='person').mean()
    return dict(uniform=collapse(n+(f-n)/6),half=collapse((n+f)/2),
                slope=collapse((f-n)/3),native=a.groupby('person')[keys].mean())


def compare(g,tag,scope,d,X,C,ix,first):
    with np.load(FIT/(scope+'-'+tag+'.npz'))as a:model=dict(a)
    assert np.array_equal(model['test'],ix+first)
    r=d.iloc[ix]
    who=idx(tag,[tag]*r.person.nunique(),seed=429)
    ans={};raw={};checks=[]
    scale=model['scale']
    def normalize(Q):
        a=Q.astype(float)
        return (a-a.mean(1,keepdims=True))/scale[:132]
    W=normalize(X[ix,:,:132])
    P=normalize(C[:,0]);I=normalize(C[:,1])
    u=W[:,:,96:]
    clock=P[:,:,96:];other=I[:,:,96:]
    bank={'real':u,'clock':clock,'disjoint':other,'reversed':np.roll(u,18,axis=-1),
          'mirror_clock':np.roll(clock,18,axis=-1),'undirected':(u+np.roll(u,18,axis=-1))*.5}
    lab=r.y.to_numpy()
    for train in ('uniform','half'):
        h=model[train+'_joint']
        eeg=W[:,:,:96]@h[:96]
        scores={t:eeg+z@h[96:]for t,z in bank.items()}
        scores.update(erp=W[:,:,:96]@model[train+'_erp'],frozen_erp=eeg,
                      real_only=u@h[96:],clock_only=clock@h[96:],disjoint_only=other@h[96:],
                      reversed_only=bank['reversed']@h[96:],mirror_clock_only=bank['mirror_clock']@h[96:],
                      clock_all=P@h,disjoint_all=I@h)
        for key in ('erp','joint'):
            ref=model[train+'_'+key+'_score']
            new=scores['real'if key=='joint'else key]
            err=np.max(abs(new-ref));changed=(hit(new,lab)!=hit(ref,lab)).sum()
            checks.append(dict(group=tag,scope=scope,training=train,method=key,n=len(r),
                  change=changed,parity=err))
            assert err<1e-8 and changed==0
        for kind,z in scores.items():raw[train+'_'+kind]=z.astype(np.float32)
        for t,truth in [('cue',lab),('first',r['first'].to_numpy()),('last',r['last'].to_numpy())]:
            hits={k:hit(z,truth)for k,z in scores.items()}
            ans[train,t]=means(r,hits)
    save(OUT/(scope+'-'+tag+'.npz'),**raw,index=ix)
    output=[];contrasts=[]
    def add(t,x,contrast,arm,train):
        v=x.to_numpy();ii=idx(tag,[tag]*len(v),seed=429)
        a,b,p=sign_test(v)
        contrasts.append(dict(scope=scope,group=tag,metric=t,train=train,arm=arm,comparison=contrast,people=len(v),
                    pos=a,neg=b,p=p,**interval(v,ii)))
    for (train,t),curves in ans.items():
        for m,v in curves.items():
            for key in v:
                y=v[key].to_numpy()
                output.append(dict(scope=scope,group=tag,metric=t,train=train,arm=key,test=m,
                       people=len(y),**interval(y,idx(tag,[tag]*len(y),seed=429))))
        if t!='cue':continue
        b=curves['slope']
        for key in ('real','clock','disjoint','reversed','mirror_clock','undirected','clock_only','disjoint_only'):
            add(t,b[key]-b.erp,'sensitivity_minus_erp',key,train)
            add(t,b[key]-b.disjoint,'sensitivity_minus_disjoint',key,train)
            add(t,b[key]-b.real,'sensitivity_minus_real',key,train)
    h=ans['half','cue']['slope']-ans['uniform','cue']['slope']
    for key in h:
        add('cue',h[key]-h.erp,'interaction',key,'contrast')
    return output,contrasts,checks


def run(groups,scopes):
    OUT.mkdir(exist_ok=True)
    output=[];effects=[];diag=[]
    start=0
    for g in groups:
        d,X=load(g)
        with np.load(HOME/(g+'.npz'))as a:C=a['X'];mapping=a['map']
        for tag in sorted(d.tag.unique()):
            ix=np.where((d.test==1)&d.with_train&(d.tag==tag))[0]
            if not len(ix):continue
            ii=np.searchsorted(mapping,ix)
            assert np.array_equal(mapping[ii],ix)
            for scope in scopes:
                u,v,q=compare(g,tag,scope,d,X,C[ii],ix,start)
                output.extend(u);effects.extend(v);diag.extend(q)
                print(g,tag,scope,'verified',len(ix),flush=True)
        start+=len(d)
    report(output,effects,diag)


def report(output,effects,diag):
    b=pd.DataFrame(effects);b['holm']=np.nan
    q=b[(b.scope=='local')&(b.train=='half')&(b.arm=='clock')&(b.comparison=='sensitivity_minus_disjoint')&
        b.group.isin(['EP','SP_FF','SP_Inv','L_RC'])].sort_values('p')
    if len(q)==4:
        b.loc[q.index,'holm']=np.minimum(1,np.maximum.accumulate(q.p.to_numpy()*np.arange(4,0,-1)))
    tab(429,'checks',diag);tab(429,'endpoints',output);tab(429,'changes',b.to_dict('records'))
    print(b[b.holm.notna()].round(5).to_string(index=False))
    print(b.query("train=='half' and comparison=='sensitivity_minus_erp'").pivot(index=['scope','group'],columns='arm',values='estimate').round(4).to_string())
    d=pd.DataFrame(output)
    print(d.query("train=='half' and scope=='local' and test=='native' and metric!='cue'").pivot(index=['group','metric'],columns='arm',values='estimate').round(4).to_string())


if __name__=='__main__':
    run(sys.argv[1:],['local','transfer'])
