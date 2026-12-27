"""S487. Original fixed-size conditional-logit path and finite-record decomposition."""
import sys
import numpy as np
import pandas as pd
from marker_inference import sufficient,direction,event_fit
from whole_run_inference import OUT as PRIOR
from whole_run_views import eeg,DEST
from bin_control import fixed_map,project,graph
from first_order import BASE,tab
from brainform_raw import F,K,data
from appliance_eeg import idx,interval
from rotation_decomposition import save

OUT=BASE/'s487out'


def physical(t):
    if len(t)!=600 or not np.all(np.diff(t)>0):raise ValueError('intact acquisition')
    d=t[None,:]-t[:,None]
    e=np.where((d>0)&(d<=100),d,0)
    return graph(e,200).astype(float)


def inputs():
    x,q,p,inv=fixed_map(250)
    sites=[];source=[];person=[];labels=[];erp=[];clocks=[];scrambled=[]
    rows=pd.read_csv(F/'mapping.csv').query("tag=='primary'").sort_values('source')
    for r in rows.itertuples():
        d=data(r)
        t=d['original']-int(r.offset)
        z,names=eeg(K,r.source)
        assert np.all(np.diff(d['original'])==np.diff(t))
        a=z[t[:,None]+np.arange(-50,150)]
        f,_=project(a,q,True)
        v,_=project(a[:,p],q,True)
        np.testing.assert_array_equal(a,a[:,p][:,inv])
        np.testing.assert_array_equal(f,v)
        # Use the native manufacturer trigger, not converted 'Target' text.
        y=d['trigger'][:,2]==1
        g=physical(d['original'])
        with np.load(DEST/K/(r.source+'.npz'))as old:
            np.testing.assert_array_equal(old['post'],f)
            np.testing.assert_array_equal(old['ticks'],t)
            def calc(edges):
                mat=np.zeros((600,600),int)
                mat[edges[:,0],edges[:,1]]=edges[:,2]
                return graph(mat,200)
            np.testing.assert_array_equal(calc(old['recorded']),g)
            gp=calc(old['permuted'])
        erp.append(f);clocks.append(g);labels.append(y);scrambled.append(gp)
        source.append(r.source)
        person.append(int(r.source.split('/')[0][4:]))
    return (np.stack(erp),np.stack(labels),np.stack(clocks),np.stack(scrambled),
            np.asarray(person),np.asarray(source))


def predict(X,Y,G,who,mode):
    # Original S434 estimator, redispatching the same functions used in the
    # 12-flash study. The variable-size S484 likelihood is not called here.
    n=5 if mode=='five'else len(set(who))
    fold=np.searchsorted(np.unique(who),who)%n
    cache=[sufficient(X[fold==k],Y[fold==k])for k in range(n)]
    for h in range(n):
        tr=fold!=h;te=~tr
        assert not set(who[te]).intersection(who[tr])
        def train(j):return direction([q for s,q in enumerate(cache)if s!=h and s!=j])
        p=np.empty_like(Y,dtype=float)
        for j in range(n):
            p[fold==j]=X[fold==j]@train(j)
        a=event_fit(G[tr],Y[tr])
        b=event_fit(np.concatenate([p[tr,:,None],G[tr]],axis=-1),Y[tr])
        for i in np.flatnonzero(te):
            yield i,p[i],a,b,h


def wins(s,y):
    d=s[y,None]-s[None,~y]
    return (d>1.e-10)+.5*(abs(d)<=1.e-10)


def decomposition(y,e,g,gp,w,a):
    nominal=physical(25*np.arange(600))
    body=(nominal[:,:2]==4).all(1)
    assert body.sum()==592
    border=~(body[y,None]&body[None,~y])
    n=nominal@w[1:];j=(g-nominal)@w[1:]
    fs=e*w[0]
    base=wins(fs,y)
    mixed=wins(fs+n+j,y)
    true=wins(fs+g@w[1:],y)
    np.testing.assert_array_equal(mixed,true)
    added=true-base
    def rate(z):return wins(z,y).mean()
    o=rate(fs+n);v=rate(fs+j);u=true.mean();b=base.mean()
    dn=.5*((o-b)+(u-v));dj=.5*((v-b)+(u-o))
    assert abs(dn+dj-added.mean())<1.e-12
    po=added[border].sum()/added.size
    pi=added[~border].sum()/added.size
    assert abs(po+pi-added.mean())<1.e-12
    return dict(erp=rate(e),graph=rate(g@a),joint_time_only=rate(g@w[1:]),
        joint=u,control=rate(fs+gp@w[1:]),no_clock=b,
        only_nominal=o,only_departure=v,nominal_marginal=dn,deviation_marginal=dj,
        actual_gain=u-rate(fs+gp@w[1:]),ideal_gain=u-b,
        boundary_pair_contribution=po,interior_pair_contribution=pi,
        boundary_weight=border.mean(),boundary_positive=y[~body].sum(),
        boundary_win=added[border].clip(0).sum(),boundary_loss=(-added[border]).clip(0).sum(),
        interior_win=added[~border].clip(0).sum(),interior_loss=(-added[~border]).clip(0).sum())


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    X,Y,G,P,who,files=inputs()
    rows=[];prior_checks=[];out={}
    for mode in ['five','LOPO']:
        for i,e,a,b,h in predict(X,Y,G,who,mode):
            k=files[i]
            result=decomposition(Y[i],e,G[i],P[i],b,a)
            if mode=='five':
                with np.load(PRIOR/K/(k+'.npz'))as z:
                    assert z['fold']==h
                    np.testing.assert_array_equal(z['Y'],Y[i])
                    def score(t):return wins(z[t],Y[i]).mean()
                    prior_checks.append(dict(erp=float(abs(z['erp']-e).max()),
                        graph_weight=float(abs(z['graph_w']-a).max()),
                        joint_weight=float(abs(z['joint_w']-b).max()),
                        graph=abs(score('graph')-result['graph']),
                        joint=abs(score('joint')-result['joint']),
                        control=abs(score('joint_perm')-result['control'])))
            rows.append(dict(source=k,who=who[i],analysis=mode,fold=h,**result))
            out[mode+str(i)+'_vote']=e
            out[mode+str(i)+'_graph']=a
            out[mode+str(i)+'_joint']=b
    d=pd.DataFrame(rows)
    checks=pd.DataFrame(prior_checks)
    d.to_csv(OUT/'estimates.csv.gz',index=False)
    save(OUT/'weights.npz',**out)
    results=[]
    for mode,r in d.groupby('analysis'):
        t=r.drop(columns=['source','analysis','fold']).groupby('who').mean()
        I=idx(K,[0]*len(t),seed=487)
        for key,x in t.items():
            results.append(dict(analysis=mode,metric=key,units=len(t),runs=len(r),
              positive=(x>1.e-10).sum(),negative=(x< -1.e-10).sum(),**interval(x.to_numpy(),I)))
    tab(487,'decomposition',results)
    tab(487,'implementation',[dict(files=len(checks),**checks.max().to_dict())])
    print(checks.max().round(11).to_dict())
    print(pd.DataFrame(results).pivot(index='metric',columns='analysis',values='estimate').round(7).to_string())


if __name__=='__main__':run()
