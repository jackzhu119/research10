"""S434. Target-free noise at measured onsets versus disjoint intervals.

Timing and target go into separate views. The graph solver and interactions
take only randomly permuted waveforms. Half-window support is fixed by S379.
"""
import sys
import numpy as np
import pandas as pd
from first_order import BASE,tab
from appliance_eeg import interval,idx
from marker_views import CFG,windows,path_audit,HOME,LINK_NAMES
from marker_inference import read,metrics,folds_by_subject,sufficient,direction,event_fit,adjust
from unordered_choices import interactions
from neighbor_spans import tests
from composition_scores import sign_test
from rotation_decomposition import save

DEST=BASE/'s434features'
OUT=BASE/'s434out'


def noise(ticks,fs,rng):
    n=int(ticks.max()+fs+1)
    signal=rng.normal(size=(n,8))
    _,post,raw=windows(signal,ticks,fs,1)
    return post.reshape(12,-1,8).astype(float),raw


def make(g):
    r,m,z=read(g)
    fs=CFG[g][0]
    path=DEST/g
    path.mkdir(exist_ok=True,parents=True)
    for key,a in m.groupby('source'):
        file=path/(key+'.npz')
        if file.is_file():continue
        values=[]
        for i in a.index:
            rng=np.random.default_rng([434,45 if g=='vr'else int(g[-2:]),i])
            t=fs+np.r_[0,np.rint(fs*z['gaps'][i]).astype(int).cumsum()]
            real=z['post'][i].reshape(12,12,-1).astype(float)
            white,wave=noise(t,fs,rng)
            independent,raw=noise(np.arange(1,13)*fs,fs,rng)
            # path_audit shuffles before computing the graph. The time argument
            # is used to evaluate edge lengths but never enters the solver.
            graph,diagnostic=path_audit(wave,t,rng)
            null,d2=path_audit(raw,np.arange(1,13)*fs,rng)
            np.testing.assert_array_equal(null,np.zeros_like(null))
            p=rng.permutation(12)
            def encode(x):return interactions(x[p])[np.argsort(p)]
            # Removed baseline and epoch scaling commute with the directional
            # cosine. For the observed EEG, use precisely the S423 normalized epochs.
            features=np.stack([encode(x)for x in (real,white,independent)])
            graph=graph.astype(np.float32)
            values.append(dict(cross=features.astype(np.float32),graph=graph,
                         white=white.astype(np.float32).reshape(12,-1),
                         disjoint=independent.astype(np.float32).reshape(12,-1),
                         blind_equal=np.array_equal(graph,z['links'][i]),edges=diagnostic[2],expected=diagnostic[3]))
        save(file,ix=a.index.to_numpy(),**{k:np.stack([v[k]for v in values])for k in values[0]})
    print(g,'marker carriers',len(m),flush=True)


def load(g,m):
    frames=[]
    for key,a in m.groupby('source'):
        with np.load(DEST/g/(key+'.npz'))as f:
            np.testing.assert_array_equal(f['ix'],a.index)
            frames.append(dict(f))
    pos=np.argsort(np.concatenate([a['ix']for a in frames]))
    return {k:np.concatenate([a[k]for a in frames])[pos]for k in frames[0]}


def infer(g,m,z,d,ix):
    who=m.person.to_numpy()[ix]
    folds=folds_by_subject(who)
    Y=z['labels'][ix]
    a=d['cross'][ix].astype(float)
    F=dict(real=a[:,0],clock=a[:,1],disjoint=a[:,2],
           mirror=np.roll(a[:,0],18,axis=-1),reverse_clock=np.roll(a[:,1],18,axis=-1),
           undirected=(a[:,0]+np.roll(a[:,0],18,axis=-1))/2)
    G={'real':z['links'][ix].astype(float),'clock':d['graph'][ix].astype(float),
       'mirror':z['links'][ix][:,:,[1,0,3,2]].astype(float),
       'disjoint':np.zeros_like(d['graph'][ix],dtype=float)}
    cache={}
    for name,x in [('real',z['post']),('clock',d['white']),('disjoint',d['disjoint'])]:
        cache[name]=[sufficient(x[ix[folds==j]],Y[folds==j])for j in range(5)]
    rows=[]
    for h in range(5):
        train=np.flatnonzero(folds!=h);test=np.flatnonzero(folds==h)
        assert not set(who[train])&set(who[test])
        def vector(name,excl=-1):
            return direction([q for j,q in enumerate(cache[name])if j not in (h,excl)])
        eeg=z['post'][ix[test]]@vector('real')
        pred={('single','real'):eeg}
        for v in ('clock','disjoint'):
            pred['single',v]=d['white'if v=='clock'else v][ix[test]]@vector(v)
        # Train ERP for development events out-of-person inside each outer train.
        post=np.full_like(Y,np.nan,dtype=float)
        post[test]=eeg
        for j in range(5):
            if j==h:continue
            u=folds==j
            post[u]=z['post'][ix[u]]@vector('real',j)
        assert np.isfinite(post).all()
        for bank,label in ((F,'cosine'),(G,'graph')):
            for source in ('real','clock'):
                w=event_fit(bank[source][train],Y[train])
                for v,b in bank.items():
                    pred[label+'_'+source,v]=b[test]@w
            yy=bank['real']
            Q=np.concatenate([post[:,:,None],yy],axis=2)
            w=event_fit(Q[train],Y[train])
            for v,b in bank.items():pred['joint_'+label,v]=post[test]*w[0]+b[test]@w[1:]
        for (key,mode),val in pred.items():
            rows.append(pd.DataFrame(dict(model=key,view=mode,person=who[test],ix=ix[test],
                    **metrics(val,Y[test]))))
    return pd.concat(rows,ignore_index=True)


def report(g):
    OUT.mkdir(exist_ok=True,parents=True)
    r,m,z=read(g);d=load(g,m)
    out=[];comparisons=[];checks=[]
    for phase,subset,ix in tests(g,m,z):
        if subset!='no_pilot':continue
        res=infer(g,m,z,d,ix)
        res.to_csv(OUT/(g+'-'+phase+'.csv.gz'),index=False)
        n=len(ix)
        info=dict(g=g,phase=phase,people=res.person.nunique(),groups=n)
        checks.append(dict(**info,equal_graph=d['blind_equal'][ix].sum(),expected=d['expected'][ix].sum(),
                 clock_edges=d['edges'][ix].sum(),real_edges=z['link_check'][ix,2].sum(),
                 real_false=z['link_check'][ix,4].sum()))
        for metric in ('auc','recall'):
            T=res.pivot_table(index='person',columns=['model','view'],values=metric)
            ii=idx(g,[g]*len(T),seed=434)
            for (model,view),v in T.items():
                out.append(dict(**info,metric=metric,model=model,view=view,**interval(v.to_numpy(),ii)))
            for model in ('joint_cosine','joint_graph','cosine_real','graph_real','graph_clock','cosine_clock','single'):
                def contrast(v,w,name):
                    a=(v-w).to_numpy()
                    p,n,q=sign_test(a)
                    comparisons.append(dict(**info,metric=metric,model=model,contrast=name,positive=p,negative=n,p=q,
                       **interval(a,ii)))
                contrast(T[model,'clock'],T[model,'disjoint'],'clock_minus_independent')
                contrast(T[model,'real'],T[model,'clock'],'real_minus_clock')
                if model!='single':contrast(T[model,'real'],T[model,'mirror'],'real_minus_reverse')
                if model.startswith('joint'):
                    contrast(T[model,'real'],T['single','real'],'gain')
    for v,p in zip(comparisons,adjust([x['p']for x in comparisons])):v['holm']=p
    tab(434,g+'_replay',out);tab(434,g+'_changes',comparisons);tab(434,g+'_checks',checks)
    a=pd.DataFrame(out).query("metric=='auc'")
    print(a.pivot(index=['phase','model'],columns='view',values='estimate').round(4).to_string())
    print(pd.DataFrame(checks).to_string(index=False))


if __name__=='__main__':
    for g in sys.argv[1:]:make(g);report(g)
