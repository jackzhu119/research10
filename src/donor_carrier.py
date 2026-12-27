"""S441. Replay stimulus-free external EEG at fixed recorded onset times.

Restricted raw material stays in the private Drive. Only summary metrics are public.
Donor controls are reused across groups, never across a training/evaluation boundary.
"""
import sys
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from marker_inference import read,metrics,adjust
from marker_views import CFG,windows
from marker_probes import Frozen,batch_cosine,single_scores
from epoch_reassembly import overlaps
from neighbor_spans import tests
from first_order import BASE,tab
from rest_controls import DEST,CONDITIONS,FS
from composition_scores import sign_test
from appliance_eeg import idx,interval
from rotation_decomposition import save
OUT=BASE/'s441out'
MODES=['clock','independent','disjoint','reverse']


def choose(g,people,condition):
    d=pd.concat([pd.read_csv(p)for p in sorted(DEST.glob('??/checks.csv'))],ignore_index=True)
    a=d[(d.condition==condition)&(d.usable==1)&(d.person!=1)].sort_values('person')
    a=a.drop_duplicates('sha256')
    if g=='bi2015':
        return {int(t):int(t)for t in sorted(set(people)&set(a.person))}
    # External donors are allocated by sorted source number, never by outcome.
    # Give priority to donors eligible in all four conditions.
    b=d[(d.usable==1)&(d.person!=1)].groupby('person').size()
    aligned=sorted(set(b[b==4].index)&set(a.person))
    pool=aligned+sorted(set(a.person)-set(aligned))
    keys=sorted(set(people))
    assert len(pool)>=len(keys)
    return dict(zip(map(int,keys),map(int,pool)))


def load_donor(k,condition,fs):
    paths=sorted(DEST.glob('??/%02d.npz'%k))
    assert len(paths)==1
    with np.load(paths[0])as v:x=v[condition].astype(float)
    assert x.shape==(60*FS,8)
    if fs==128:x=resample_poly(x,1,4,axis=0)
    assert x.shape==(60*fs,8)
    return x


def origins(gaps,fs,n,rng):
    G=np.rint(gaps*fs).astype(int)
    np.testing.assert_equal(G,gaps*fs)
    t=np.column_stack([np.zeros(len(G),int),G.cumsum(1)])
    offset=rng.integers(fs,n-fs-np.maximum(t[:,-1],11*fs))
    clock=t+offset[:,None]
    null=offset[:,None]+rng.random(t.shape).argsort(1)*fs
    independent=rng.integers(fs,n-fs,size=t.shape)
    assert (np.diff(np.sort(null,axis=1))>=fs).all()
    return np.stack([clock,independent,null,clock],axis=1)


def graph_wave(x):
    h=x.shape[-1]
    A=overlaps(x.astype('float32'))
    return A,np.column_stack([(A>0).sum(0),(A>0).sum(1),A.sum(0)/h,A.sum(1)/h])


def verify_graph(raw,ticks,rng):
    out=[];summary=np.zeros(6,int)
    for i,(x,t)in enumerate(zip(raw,ticks)):
        p=rng.permutation(len(t));b=p.argsort()
        a,v=graph_wave(x[p])
        D=a[b][:,b]
        L=t[None,:]-t[:,None]
        actual=np.where((L>0)&(L<=x.shape[-1]//2),L,0)
        summary+=np.array([int(np.array_equal(D,actual)),(D>0).sum(),(actual>0).sum(),
                  ((D>0)&(D!=actual)).sum(),((actual>0)&(D!=actual)).sum(),int(np.all(np.isfinite(v)))])
        out.append(v[b])
    return np.stack(out),summary


def draw(X,gaps,fs,rng):
    # No class vector or event identities received.
    T=origins(gaps,fs,len(X),rng)
    posts=[];checks=[];graphs=[]
    for j,name in enumerate(MODES):
        A=X[::-1]if name=='reverse'else X
        t=T[:,j]
        _,q,e=windows(A,t.ravel(),fs,4)
        posts.append(q.reshape(len(t),12,12,8))
        if name=='independent':
            checks.append(np.zeros(6,int));graphs.append(np.zeros((len(t),12,4)))
        else:
            v,c=verify_graph(e.reshape(len(t),12,-1),t,rng)
            checks.append(c);graphs.append(v)
    return T,np.stack(posts,axis=1),np.stack(graphs,axis=1),np.stack(checks)


def probe(g,phase,m,z,ix,condition,observer,folder):
    fs=CFG[g][0]
    P=observer
    selection=choose(g,P.who,condition)
    assert len(selection)==len(set(selection.values()))
    use=np.isin(P.who,list(selection))
    # Keep original folds in subgroup analyses. No additional donor is used
    # to train either the frozen ERP or interaction probe.
    who=P.who[use]
    f=P.f[use]
    labels=P.y[use]
    n=len(who)
    assert set(f)==set(range(5))
    rows=[];params={}
    carries=np.empty((n,len(MODES),12,12,8),np.float32)
    geo=np.zeros((n,len(MODES),12,4))
    offsets=np.zeros((n,len(MODES),12),int)
    checks=np.zeros((len(MODES),6),int)
    donors=np.empty(n,int)
    for key,donor in selection.items():
        u=who==key
        X=load_donor(donor,condition,fs)
        rng=np.random.default_rng([441,int(g[-2:]),key,*map(ord,phase)])
        t,v,h,c=draw(X,z['gaps'][ix[use][u]],fs,rng)
        carries[u]=v;geo[u]=h;offsets[u]=t;checks+=c
        donors[u]=donor
    for j in range(5):assert not set(donors[f==j])&set(donors[f!=j])
    info=dict(g=g,phase=phase,condition=condition,eligible=n,total=len(ix),
             subjects=len(set(who)),donors=len(set(donors)))
    diagnostics=[]
    def add(mode,model,score):
        ev=metrics(score,labels)
        rows.append(pd.DataFrame(dict(person=who,ix=ix[use],model=model,mode=mode,**ev)))
        params[mode+'_'+model]=score
    for model,V in P.scores.items():add('original',model,V[use])
    for j,mode in enumerate(MODES):
        a=carries[:,j]
        s=single_scores(a,labels,f)
        add(mode,'single_donor',s)
        # Actual ERP scores remain fixed for all observations in joint arms.
        c=np.empty((n,12,36))
        err=0.
        for p in range(0,n,64):
            B=a[p:p+64]
            F=batch_cosine(B)
            permutation=np.random.default_rng([441,p,j]).permutation(12)
            check=batch_cosine(B[:,permutation])[:,permutation.argsort()]
            err=max(err,float(np.max(abs(F-check))))
            c[p:p+len(B)]=check
        assert err<1.e-10
        def run(k,x,w):
            b,u=w
            q=u[f];base=P.erp[use]*q[:,:1]
            single=np.einsum('nkc,nc->nk',x,b[f])
            term=np.einsum('nkc,nc->nk',x,q[:,1:])
            joint=base+term
            np.testing.assert_allclose(joint-term,base,atol=1.e-12)
            add(mode,k,single);add(mode,'joint_'+k,joint)
        run('cosine',c,P.w)
        report=dict(**info,mode=mode,permutation_error=err,erp_changes=0)
        if mode!='independent':
            run('graph',geo[:,j],P.links)
            report.update(dict(zip(['all_edges_exact','recovered','feasible','extra','lost','finite'],checks[j])))
        diagnostics.append(report)
    save(folder/(condition+'.npz'),ix=ix[use],donors=donors,origins=offsets,fold=f,**params)
    d=pd.concat(rows,ignore_index=True)
    d.to_csv(folder/(condition+'.csv.gz'),index=False)
    return d,info,diagnostics


def run(g):
    _,m,z=read(g)
    checks=[];results=[];comparisons=[]
    for phase,subset,ix in tests(g,m,z):
        if subset!='no_pilot':continue
        if g=='bi2012'and phase!='online':continue
        folder=OUT/(g+'-'+phase)
        folder.mkdir(exist_ok=True,parents=True)
        ob=Frozen(g,phase,m,z,ix)
        for condition in CONDITIONS if g=='bi2012'else CONDITIONS[:1]:
            d,info,diagnostic=probe(g,phase,m,z,ix,condition,ob,folder)
            checks.extend(diagnostic)
            for metric in ('auc','recall'):
                S=d.pivot_table(index='person',columns=['model','mode'],values=metric)
                assert not S.isna().any().any()
                ii=idx(g,[g]*len(S),seed=441)
                for (model,mode),h in S.items():
                    results.append(dict(**info,metric=metric,model=model,mode=mode,**interval(h.to_numpy(),ii)))
                for model in ('single_donor','cosine','joint_cosine','graph','joint_graph'):
                    x=S[model,'clock']
                    ref=dict(disjoint=S[model,'disjoint'],reverse=S[model,'reverse'])
                    if (model,'independent')in S:ref['independent']=S[model,'independent']
                    if model.startswith('joint_'):ref['erp']=S['single','original']
                    else:ref['chance']=.5 if metric=='auc'else 1/6
                    if model!='single_donor':ref['original']=S[model,'original']
                    for kind,b in ref.items():
                        diff=(x-b).to_numpy()
                        pos,neg,p=sign_test(diff)
                        comparisons.append(dict(**info,metric=metric,model=model,contrast='clock_minus_'+kind,
                               pos=pos,neg=neg,p=p,**interval(diff,ii)))
            print(g,phase,condition,info['eligible'],'verified',flush=True)
    for q,p in zip(comparisons,adjust([a['p']for a in comparisons])):q['holm']=p
    for tag,V in [('scores',results),('changes',comparisons),('checks',checks)]:tab(441,g+'_'+tag,V)
    print(pd.DataFrame(results).query("metric=='auc'").pivot(index=['phase','condition','model'],columns='mode',values='estimate').round(4).to_string())


if __name__=='__main__':
    for name in sys.argv[1:]:run(name)
