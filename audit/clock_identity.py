"""S471. Predict overlap evidence from physical clocks alone.
No sensor data enter the predictor or the reference clock construction.
"""
import sys
import numpy as np
import pandas as pd
from first_order import BASE,LCD,tab,load_records,blocks
from marker_views import CFG
from marker_inference import folds_by_subject,read,event_fit,metrics
from marker_substitution import OUT as OLD,DEST as CARRIER
from neighbor_spans import tests
from appliance_eeg import idx,interval,collect
from command_traces import HOME as COMMAND
from rotation_decomposition import save

OUT=BASE/'s471out'

def implied(t,width):
    """The edge A_ij is supported by at least half of a matched snippet."""
    t=np.asarray(t)
    if (t.ndim!=2 or not t.size or t.shape[1]<2 or t.dtype.kind not in 'iu' or (t<0).any()
            or (t>=2**62).any()or (np.diff(np.sort(t),axis=1)==0).any() or width<4):
        raise ValueError('unique sample onsets and a nontrivial window required')
    t=t.astype(np.int64)
    delta=t[:,None,:]-t[:,:,None]
    valid=(delta>0)&(delta<=width//2)
    A=np.where(valid,delta,0)
    out=np.stack([valid.sum(1),valid.sum(2),A.sum(1)/width,A.sum(2)/width],axis=-1)
    closest=np.where(valid,delta,width).min(2)
    node=np.stack([~valid.any(1),np.where(closest<width,closest,0)],axis=-1)
    consecutive=np.diff(np.sort(t,axis=1),axis=1)<=width//2
    return out.astype('float32'),node,consecutive,valid.sum((1,2))

def lee():
    outcomes=[]
    d=load_records(BASE/'s281')
    for g in (*LCD,'BS'):
        a=collect(g,['key','order','digits'],'s379features')
        path=sorted((BASE/'s379features'/g).glob('*.npz'))[0]
        with np.load(path)as v:w=v['wave'].shape[-1]
        lookup={f'{u.stream}-{u.number}':u for u in blocks(d,g,'Q')}
        t=np.stack([np.asarray(lookup[k].ticks)[p]for k,p in zip(a.key,a.order)])
        _,node,p,edges=implied(t,w)
        with np.load(COMMAND/(g+'.npz'))as z:
            np.testing.assert_array_equal(z['key'],a.key)
            q=z['ctrl']
            chosen=a.digits[np.arange(len(t)),t.argmin(1)]-1
            hit=(chosen==z['Y']).sum()
        def errors(j):return (node!=q[:,j]).any((1,2)).sum()
        outcomes.append(dict(device=g,commands=len(t),flashes=t.size,people=len(set(lookup[k].person for k in a.key)),
            width=w,all_edges=edges.sum(),successive=p.sum(),complete=p.all(1).sum(),
            unique_root=(node[:,:,0].sum(1)==1).sum(),matched_cue=hit,
            eeg_node_disagreements=errors(0),surrogate_disagreements=errors(1)))
    tab(471,'lee',outcomes)
    print(pd.DataFrame(outcomes).to_string(index=False))

def controls(g):
    r,m,z=read(g)
    rate=CFG[g][0]
    width=round(.2*rate)+round(.6*rate)
    gap=np.rint(z['gaps']*rate).astype(int)
    np.testing.assert_allclose(gap/rate,z['gaps'],atol=1e-10)
    t=np.column_stack([np.zeros(len(gap),int),gap.cumsum(1)])
    F,N,linked,count=implied(t,width)
    # Assertions against separately constructed, shuffled raw waveform views.
    wave=z['links']
    surrogate=np.full_like(F,np.nan)
    for sid,b in m.groupby('source'):
        with np.load(CARRIER/g/(sid+'.npz'))as x:
            np.testing.assert_array_equal(x['ix'],b.index.to_numpy())
            surrogate[b.index]=x['graph']
    assert np.isfinite(surrogate).all()
    realbad=(F!=wave).any((1,2))
    whitebad=(F!=surrogate).any((1,2))
    def registry(sel,tag):
        q=linked[sel]
        paths=z['link_check'][sel,0].astype(bool)
        return dict(release=g,condition=tag,people=m.person.iloc[sel].nunique(),groups=len(sel),width=width,
            events=12*len(sel),total_edges=count[sel].sum(),consecutive=q.sum(),possible=q.size,
            connected=q.all(1).sum(),observed_path=paths.sum(),path_disagreement=(paths!=q.all(1)).sum(),
            mae=np.abs(F[sel]-wave[sel]).mean(),eeg_mismatch=realbad[sel].sum(),
            surrogate_mismatch=whitebad[sel].sum(),false_edges=z['link_check'][sel,4].sum(),
            independent_links=z['link_check'][sel,9].sum())
    reg=[registry(np.arange(len(m)),'all_recorded_technical')]
    rows=[];checks=[]
    for phase,subset,ix in tests(g,m,z):
        if subset!='no_pilot':continue
        reg.append(registry(ix,phase))
        person=m.person.to_numpy()[ix]
        f=folds_by_subject(person)
        Y=z['labels'][ix]
        X=F[ix].astype(float)
        H=np.full(Y.shape,np.nan)
        for k in range(5):
            tr=f!=k;te=~tr
            assert set(person[tr]).isdisjoint(person[te])
            H[te]=X[te]@event_fit(X[tr],Y[tr])
        if not np.isfinite(H).all():raise ValueError('unscored group')
        score=metrics(H,Y)
        original=pd.read_csv(OLD/(g+'-'+phase+'.csv.gz'))
        def variable(model,view):
            q=original[(original.model==model)&(original.view==view)].set_index('ix').loc[ix]
            np.testing.assert_array_equal(q.person,person)
            return q
        empirical=variable('graph_real','real')
        a=variable('single','real').auc.to_numpy()
        j=variable('joint_graph','real').auc.to_numpy()
        v=variable('joint_graph','clock').auc.to_numpy()
        d=variable('joint_graph','disjoint').auc.to_numpy()
        capture=pd.DataFrame(dict(person=person,formula=score['auc'],waveform=empirical.auc.to_numpy(),
            eeg=a,joint=j,white_context=v,disjoint_context=d,above_nominal=score['auc']-.5,
            augmented=j-a,carrier=v-d))
        entries=[('primary',np.ones(len(ix),bool))]
        if g=='bi2014':entries.append(('same_predictions_exclude_61_62',~np.isin(person,[61,62])))
        for status,sel in entries:
            cid=dict(release=g,condition=phase,sample=status)
            checks.append(dict(**cid,groups=sel.sum(),difference_auc=(abs(empirical.auc.to_numpy()-score['auc'])[sel]>1e-12).sum(),
                         difference_recall=(abs(empirical.recall.to_numpy()-score['recall'])[sel]>1e-12).sum(),
                         difference_joint=(abs(j-v)[sel]>1e-12).sum()))
            u=capture.loc[sel].groupby('person').mean()
            I=idx('site',[0]*len(u),seed=471)
            for name,values in u.items():
                rows.append(dict(**cid,people=len(u),groups=sel.sum(),endpoint=name,**interval(values.to_numpy(),I)))
        save(OUT/(g+'_'+phase+'.npz'),ids=ix,who=person,H=H,Y=Y,f=f)
    tab(471,g+'_registry',reg);tab(471,g+'_scores',rows);tab(471,g+'_agreement',checks)
    print(pd.DataFrame(reg)[['release','condition','groups','connected','eeg_mismatch','surrogate_mismatch','path_disagreement']].to_string(index=False))
    print(pd.DataFrame(rows).query("sample=='primary'").pivot(index='condition',columns='endpoint',values='estimate')[['formula','eeg','joint','augmented']].round(4).to_string())
    print('held mismatches',pd.DataFrame(checks)[['difference_auc','difference_recall','difference_joint']].sum().to_list())

if __name__=='__main__':
    for key in sys.argv[1:]:
        if key=='lee':lee()
        else:controls(key)
