"""S485. Keep displayed labels and attended row/column separate from instruction position."""
from itertools import permutations
import re
import numpy as np
import pandas as pd
from first_order import BASE,tab
from speller_download import FOLDER,streams
from whole_run_inference import OUT as ERP
from rotation_decomposition import save
from marker_inference import adjust
from composition_scores import sign_test
from appliance_eeg import idx,interval

STUDY='nm001791'
OUT=BASE/'s485out'
PERM=np.array(list(permutations(range(5))))


def decode(a):
    a=np.asarray(a)
    if a.shape!=(2,)or a[0]<0 or a[0]>=6 or a[1]<6 or a[1]>=12:
        raise ValueError('expected one of each family')
    return int(a[0]*6+a[1]-6)


def trials(file):
    v=pd.read_csv(FOLDER/STUDY/(file+'_events.tsv'),sep='\t').value.to_numpy()
    a=v[v!=898]
    rep={1:3,2:5,3:10}[int(re.search(r'run-(\d+)',file)[1])]
    ch=int(re.search(r'acq-(\d+)',file)[1])
    person=int(file.split('/')[0][4:])
    with np.load(ERP/STUDY/(file+'.npz'))as z:posts=z['erp'];tags=z['Y']
    on=np.flatnonzero(a==32779)
    assert len(on)==len(posts)==rep*12*5
    boundary=[np.flatnonzero(a==u)for u in (32777,32773,32774)]
    if not all(len(b)==5 for b in boundary):raise ValueError('not five commands')
    for j,(cue,start,stop)in enumerate(zip(*boundary)):
        # Parse displayed IDs without using target values.
        p=np.flatnonzero((on>start)&(on<stop))
        code=a[on[p]-1]-33025
        assert len(p)==12*rep
        if not np.array_equal(np.sort(code.reshape(rep,12),axis=1),
                np.tile(np.arange(12),(rep,1))):raise ValueError('invalid display roster')
        vis=visible(code,posts[p])
        # Cue is outside the run of flashes, used here only to test the key.
        labels=a[on[p]-2]==33285
        np.testing.assert_array_equal(labels,tags[p])
        roles=code[labels]
        r=np.unique(roles)
        pair=decode(r)
        assert np.isin(code,r).tolist()==labels.tolist()
        rest=a[cue:start]
        announced=decode(np.sort(rest[(rest>=33025)&(rest<=33036)]-33025))
        yield dict(person=person,acq=ch,repeats=rep,trial=j,truth=pair,
                   incorrect_key=int(pair!=announced),first=vis[0],score=vis[1],
                   ids=code,labels=labels)


def visible(code,erp):
    code=np.asarray(code);erp=np.asarray(erp)
    if code.ndim!=1 or code.shape!=erp.shape or not np.isfinite(erp).all():
        raise ValueError('visible calls')
    if code.dtype.kind not in 'iu' or not np.array_equal(np.unique(code),np.arange(12)):
        raise ValueError('expected a complete roster')
    n=np.bincount(code)
    if np.ptp(n):raise ValueError('unbalanced exposure')
    first=decode(np.array([code[code<6][0],code[code>=6][0]]))
    u=np.bincount(code,weights=erp)/n
    return first,(u[:6,None]+u[None,6:]).reshape(-1)


def winner(scores):
    a=np.asarray(scores,dtype=float)
    if not np.isfinite(a.max(-1)).all():raise ValueError('empty')
    m=a>=a.max(-1,keepdims=True)-1.e-10
    return m/m.sum(-1,keepdims=True)


def blind(other,scores):
    """Return per-trial predictions based only on the other keys and waveform votes."""
    other=np.asarray(other);scores=np.asarray(scores)
    if other.ndim!=2 or other.shape[1]!=5 or other.dtype.kind not in 'iu' or len(other)==0:
        raise ValueError('other participants')
    if np.any((other<0)|(other>=36))or scores.shape!=(5,36):
        raise ValueError('malformed panel')
    k=np.eye(36)[other].sum(0)
    pooled=k.sum(0,keepdims=True)
    I=np.arange(5)
    ordinal=winner(k)
    def joint(c):
        return winner(np.where(c>0,scores,-np.inf))
    shifted=k[PERM]
    mean_index=winner(shifted).mean(0)
    mean_joint=joint(shifted).mean(0)
    # Independent derivation by averaging five Latin rotations.
    ri=(I[None,:]+I[:,None])%5
    np.testing.assert_allclose(mean_index,ordinal[ri].mean(0),atol=1.e-13,rtol=0)
    np.testing.assert_allclose(mean_joint,joint(k[ri]).mean(0),atol=1.e-13,rtol=0)
    return dict(erp=winner(scores),ordinal=ordinal,ordinal_rerouted=mean_index,
          pool=np.repeat(winner(pooled),5,axis=0),joint=joint(k),
          joint_rerouted=mean_joint,pool_joint=joint(pooled),count=np.full_like(scores,1/36.,dtype=float))


def run():
    artifacts=[];audit=[]
    source=[z for file in streams(STUDY)for z in trials(file)]
    table=pd.DataFrame(source)
    assert len(table)==600
    if table.incorrect_key.sum():raise ValueError('conflicting cue and status channels')
    for (acq,rep),a in table.groupby(['acq','repeats']):
        people=np.sort(a.person.unique())
        assert len(people)==10
        y=a.pivot(index='person',columns='trial',values='truth').loc[people].to_numpy()
        assert y.shape==(10,5)
        archive={}
        seqs=[]
        for j,who in enumerate(people):
            b=a[a.person==who].sort_values('trial')
            other=y[people!=who]
            score=np.stack(b.score)
            forecasts=blind(other,score)
            forecasts['first']=np.eye(36)[b['first'].to_numpy()]
            truth=y[j]
            for name,t in forecasts.items():
                assert t.shape==(5,36)and np.allclose(t.sum(1),1)
                archive[str(who)+'_'+name]=t
            archive[str(who)+'_key']=truth
            archive[str(who)+'_order']=np.stack(b.ids)
            seqs.extend([tuple(v)for v in b.ids])
            for i in range(5):
                artifacts.append(dict(person=who,acq=acq,repeats=rep,trial=i,
                    **{h:v[i,truth[i]]for h,v in forecasts.items()}))
        save(OUT/('acq%d_repeat%d.npz'%(acq,rep)),**archive)
        audit.append(dict(channels=acq,repeats=rep,people=len(people),commands=len(a),
                          cue_mismatch=a.incorrect_key.sum(),distinct_schedules=len(set(seqs)),
                          ordered_keys=len(set(map(tuple,y))),distinct_keys=len(set(y.ravel())),
                          constant_positions=int(np.sum(np.ptp(y,axis=0)==0))))
    r=pd.DataFrame(artifacts)
    r.to_csv(OUT/'scores.csv.gz',index=False)
    tab(485,'audit',audit)
    output=[];conditions=[];effects=[];primary=[]
    cols=[k for k in r.columns if k not in ('person','acq','repeats','trial')]
    for (ch,rep),u in [(('all','all'),r),*r.groupby(['acq','repeats'])]:
        v=u.groupby('person')[cols].mean()
        I=idx(str(ch),np.zeros(len(v)),seed=485)
        m=dict(channels=ch,repeats=rep,people=len(v),commands=len(u))
        for key in cols:
            row=dict(**m,method=key,**interval(v[key].to_numpy(),I))
            (output if ch=='all'else conditions).append(row)
        for l,k in [('ordinal','ordinal_rerouted'),('joint','erp'),('joint','joint_rerouted'),
                    ('pool_joint','erp'),('first','count')]:
            z=(v[l]-v[k]).to_numpy()
            pos,neg,p=sign_test(z)
            data=dict(**m,left=l,right=k,pos=pos,neg=neg,p=p,**interval(z,I))
            effects.append(data)
            if ch=='all'and (l,k)in [('ordinal','ordinal_rerouted'),('joint','erp')]:primary.append(data.copy())
    assert len(primary)==2
    for t,v in zip(primary,adjust([r['p']for r in primary])):t['holm']=v
    tab(485,'scores',output);tab(485,'conditions',conditions)
    tab(485,'contrasts',effects);tab(485,'primary',primary)
    print(pd.DataFrame(output)[['method','estimate','ci025','ci975']].to_string(index=False))
    print(pd.DataFrame(primary).to_string(index=False))


if __name__=='__main__':run()
