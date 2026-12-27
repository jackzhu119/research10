"""S421. Separate factual and operator-assigned endpoints in a cyclic crossing."""
import sys
import numpy as np
import pandas as pd
from operator_orbit import HOME,OUT,MODES
from held_appliance import pool
from first_order import LCD,tab,BASE
from noise_pretraining import newton
from appliance_eeg import hit,bits,idx,interval
from rotation_decomposition import save


def report(name):
    OUT.mkdir(exist_ok=True)
    frames,p,y,fold=pool(name)
    k=frames[0].k
    q=[];errors=[];X=[]
    for i,f in enumerate(frames):
        with np.load(HOME/f.g/(f.stream+'.npz'))as a:
            assert a['index']==i
            if not a['valid']:continue
            q.append(i)
            X.append(a['X'])
            errors.append([a['check'],a['storage']])
    q=np.asarray(q)
    errors=np.stack(errors)
    assert len(q)>0
    D=np.stack(X)
    del X
    n,c,m,l,e=D.shape
    assert c==l==k and m==len(MODES)
    first=np.array([frames[i].digits[0]-1 for i in q])
    last=np.array([frames[i].digits[-1]-1 for i in q])
    person=p[q]
    g=[frames[i].g for i in q]
    rows=[];checks=[];coef={}
    for label,end in [('first',first),('last',last)]:
        operator=(end[:,None]+np.arange(k))%k
        assert (operator[:,0]==end).all()and (operator[:,1:]!=end[:,None]).all()
        for h,training in enumerate(MODES):
            W=np.empty((n,e))
            for i in range(5):
                train=fold[q]!=i
                A=D[train,0,h].astype(float)
                s=np.sqrt((A*A).mean((0,1)))
                w=newton(A/s,end[train])/s
                assert not set(person[train])&set(person[~train])
                coef[label+'_'+training+'_'+str(i)]=w
                W[~train]=w
            for j,mode in enumerate(MODES):
                L=np.einsum('nbkc,nc->nbk',D[:,:,j],W)
                def accuracy(y):
                    return hit(L.reshape(-1,k),y.ravel()).reshape(n,k)
                a=accuracy(operator)
                b=accuracy(np.repeat(end,k))
                oracle=accuracy(np.repeat(y[q],k))
                assert np.array_equal(a[:,0],b[:,0])
                if h==j and mode!='disjoint':
                    with np.load(BASE/'s419out'/(name+'-probes.npz'))as pp:
                        assert np.array_equal(q,pp['indices'])
                        old=pp[training+'_after_'+label]
                    delta=abs(old-L[:,0]).max()
                    disagree=np.sum(hit(old,end)!=a[:,0])
                    checks.append(dict(g=name,label=label,training=training,total=len(frames),n=n,not_scored=len(frames)-n,
                         identity_error=errors[:,0].max(),precision=errors[:,1].max(),score_error=delta,disagreement=disagree))
                    assert delta<1.e-3 and disagree==0,(delta,disagree)
                A=a[:,1:].mean(1);B=b[:,1:].mean(1)
                fields=dict(aligned=a[:,0],op_all=a.mean(1),factual_all=b.mean(1),op_other=A,
                             factual_other=B,difference_other=A-B,
                             op_minus_chance=a.mean(1)-1/k,factual_minus_chance=b.mean(1)-1/k,
                             aligned_minus_factual=a[:,0]-b.mean(1),aligned_minus_operator=a[:,0]-a.mean(1),
                             cue_aligned=oracle[:,0],cue_marginal=oracle.mean(1))
                rows.append(pd.DataFrame(dict(g=g,person=person,number=q,label=label,training=training,
                                      mode=mode,same=first==last,**fields)))
            print(name,label,training,flush=True)
    save(OUT/(name+'-params.npz'),**coef)
    pd.DataFrame(checks).to_csv(OUT/(name+'-checks.csv'),index=False)
    z=pd.concat(rows,ignore_index=True)
    z.to_csv(OUT/(name+'.csv'),index=False)
    print(z.query("training=='real' or training=='disjoint'").groupby(['label','training','mode'])[
         ['aligned','op_all','factual_all','op_other','factual_other']].mean().round(4).to_string(),flush=True)


def summary(names):
    h=pd.concat([pd.read_csv(OUT/(t+'.csv'))for t in names],ignore_index=True)
    checks=pd.concat([pd.read_csv(OUT/(t+'-checks.csv'))for t in names],ignore_index=True)
    tab(421,'checks',checks)
    results=[]
    for g in ([*LCD,'LCD']if 'LCD'in names else [])+(['BS']if 'BS'in names else []):
        d=h[h.g.isin(LCD)if g=='LCD'else h.g==g]
        for case,v in [('all',d),('same',d[d.same]),('different',d[~d.same])]:
            for (target,tr,te),q in v.groupby(['label','training','mode']):
                if case!='all'and (te!='real' or tr!='real' or target!='last'):continue
                M=q.groupby(['g','person'])[list(d.columns[7:])].mean()
                ii=idx(g,M.index.get_level_values('g'),seed=421)
                for key in M:
                    results.append(dict(g=g,subset=case,target=target,training=tr,evaluation=te,result=key,people=len(M),n=len(q),
                                         **interval(M[key].to_numpy(),ii)))
    tab(421,'effects',results)


if __name__=='__main__':
    if sys.argv[1]=='summary':summary(sys.argv[2:])
    else:
        for g in sys.argv[1:]:report(g)
