"""S648, paired command identity check. All decoders frozen before this diagnostic.
Match in native position within phase, never by inferred sentence alignment.
"""
import sys,json
from collections import defaultdict
from itertools import combinations
import numpy as np,pandas as pd
from command_support import audit
from first_order import BASE,ROOT,tab,load_records,blocks,LCD
from keyboard_controls import DEST as SCRIPT,seal as original,credit
from crossover_choices import roster,OUT as FULL,seal as sealed,target_map
from keyboard_portability import VIEW,design_only
from crossover_transfer import rows,partition
from typing_packets import digest
from rotation_decomposition import save
from openbmi_table import NATIVE,OB,codebook,instruction,name
from hashlib import sha256

SRC=BASE/'s648same'
OUT=BASE/'s648result'
TAGS=(*LCD,'BS','eye','won','Lee','cb','comb','rc')
EPS=2.e-10


def store(tag,entries):
    names=list(entries[0])
    assert all(set(z)==set(names)for z in entries)
    x={name:np.concatenate([q[name]for q in entries])for name in names}
    assert all(len(a)==len(x['target'])for a in x.values())
    assert all(a.dtype.kind in 'iu bf'.replace(' ','')for a in x.values())
    save(SRC/(tag+'.npz'),**x)


def appliance():
    d=load_records(BASE/'s281')
    for g in (*LCD,'BS'):
        tests=blocks(d,g,'Q')
        by={f.stream:f for f in tests}
        assert len(by)==len(tests)
        arr=[]
        for i in sorted(set(f.person for f in tests)):
            cases=[f for f in tests if f.person==i]
            extra={}
            if g in LCD:
                with np.load(BASE/'s378out'/g/f'{i:02d}.npz')as z:
                    cases=[by[s]for s in z['key']]
                    assert len(cases)==len(set(z['key']))
                    assert all(f.person==i and f.number==j for f,j in zip(cases,z['frame']))
                    np.testing.assert_array_equal(z['answer'],[a.cue-1 for a in cases])
                    np.testing.assert_array_equal(z['ids'],np.array([a.digits for a in cases])-1)
                    for m in ['eeg','joint','order','sym_joint']:
                        extra[m]=credit(z[m+'_10'])
            keys=np.array([f.trial for f in cases])
            a=np.array([f.digits for f in cases])-1
            assert len(keys)==len(set(keys))
            arr.append(dict(person=np.full(len(keys),i),phase=0*keys,position=keys,
                     design=np.eye(cases[0].k,dtype='u1')[a],target=np.array([f.cue-1 for f in cases]),**extra))
        assert sum(len(a['target'])for a in arr)==len(tests)
        store(g,arr)


def keyboards():
    sealed();original()
    lookup=target_map();codes=codebook()
    registry=pd.read_csv(ROOT/'results/S566/seal.csv').set_index('tag')
    assert digest(list((NATIVE/'mapping').glob('*.npz')))==registry.loc['mapping'].to_dict()
    out=defaultdict(list)
    details=defaultdict(int)
    for g,i,v,k in roster():
        with np.load(FULL/k)as z:pred={'eeg':z['full']}
        if g in VIEW:
            a=design_only(g,k)
            with np.load(VIEW[g]/'scoring'/k)as z:y=z['answer']
            with np.load(SCRIPT/k)as z:
                np.testing.assert_allclose(pred['eeg'],z['eeg'],atol=1.e-12,rtol=0)
                pred.update(order=z['order'],joint=z['joint'])
                pos=z['trial']
                idx=np.arange(len(y))+(0 if g=='eye'else 7*(v-8))
                np.testing.assert_array_equal(pos,idx)
        else:
            a,t=rows(k[:-4])
            ref=partition()[k[:-4]][4]
            assert tuple(sha256(x.astype('u1').tobytes()).hexdigest()for x in a)==ref
            pos=np.arange(len(a))
            if g=='Lee':
                with np.load(NATIVE/'mapping'/name(OB,i,v,'test'))as z:
                    role=z['source_order'].reshape(-1,60)
                    assert np.array_equal(t,z['t'].reshape(-1,60))
                    ix=z['source']
                same=(role[:,:,None]==codes).all(1)
                assert (same.sum(1)==1).all()and (a==codes).all()
                y=same.argmax(1)
                np.testing.assert_array_equal(y,instruction('test'))
                np.testing.assert_array_equal(ix//60,np.arange(t.size)//60)
                assert np.all(np.diff(t.ravel()[ix])>0)
                details['different_origin']+=int((t.argmin(1)!=0).sum())
                details['role_verified']+=len(y)
                # Use the earliest recorded timestamp for the first-mask
                # reference. Do not reindex EEG credit or command identities.
                a=a.reshape(-1,36)[ix].reshape(a.shape)
                assert np.array_equal(a[np.arange(len(a)),:,y],role.ravel()[ix].reshape(t.shape))
            else:
                y=lookup[g,i,v]
                assert np.all(np.diff(t)>0)
        out[g].append(dict(person=np.full(len(a),i),phase=np.full(len(a),v),
             position=pos,design=a,target=y,**pred))
    for g,x in out.items():store(g,x)
    assert details['role_verified']==3744
    tab(648,'ordering',[dict(panel='Lee',**details)])


def make():
    SRC.mkdir(exist_ok=True)
    appliance();keyboards()
    info=[]
    for g in TAGS:
        f=SRC/(g+'.npz')
        with np.load(f)as z:
            info.append(dict(panel=g,n=len(set(z['person'])),commands=len(z['target']),**digest([f])))
    assert sum(r['commands'] for r in info)==1796+420+6816
    tab(648,'seal',info)
    print('verified records',sum(r['commands'] for r in info))


def original_check(g,y,u,p):
    out=[]
    for name,a in p.items():
        z=a[np.arange(len(y)),y]
        rate=np.mean([z[u==i].mean()for i in np.unique(u)])
        ref=None
        if g in LCD or g=='BS':
            if name=='first':
                c=pd.read_csv(ROOT/'results/S376/coverage.csv').query('phase=="Q"').set_index('g').loc[g]
                assert c.first_correct==z.sum()and c.blocks==len(z)
                ref=rate
            else:
                t=pd.read_csv(ROOT/'results/S378/commands.csv')
                ref=t[(t.g==g)&(t.passes==10)&(t.model==name)].estimate.item()
        elif name!='first':
            if g in VIEW:
                t=pd.read_csv(ROOT/'results/S625/levels.csv')
                ref=t[(t.study==g)&(t.phase=='first')&(t.method==name)]['mean'].item()
                if name=='eeg':
                    x=pd.read_csv(ROOT/'results/S645/levels.csv').set_index('panel').loc[g,'full']
                    np.testing.assert_allclose(ref,x,atol=EPS,rtol=0)
            else:
                assert name=='eeg'
                ref=pd.read_csv(ROOT/'results/S645/levels.csv').set_index('panel').loc[g,'full']
        if ref is not None:np.testing.assert_allclose(ref,rate,atol=EPS,rtol=0)
        out.append(dict(panel=g,model=name,commands=len(y),participants=len(np.unique(u)),
                  raw_person=rate,raw_event=z.mean(),linked=ref is not None))
    return out


def summarize(panel,group,n,rows):
    if not rows:return []
    z=pd.DataFrame(rows)
    n_pairs=len(z)
    i,j=z.i.to_numpy(),z.j.to_numpy()
    assert i.max()<n and j.max()<n and (i<j).all()
    for k in ['own','cross','excess']:
        if 'joint_'+k in z:z['joint_minus_eeg_'+k]=z['joint_'+k]-z['eeg_'+k]
    v=z.drop(columns=['i','j','pairs','discordant'])
    if group=='position':
        v['rotated_gain']=v.rotated_support-v.support
        v['first_minus_row']=v.first_own-v.uniform_row
    else:assert (v.first_excess.abs()<EPS).all()
    # Resample identities on both sides of the comparison.
    r=np.random.default_rng(648)
    boot=[]
    for _ in range(40):
        w=r.multinomial(n,np.ones(n)/n,250)
        m=w[:,i]*w[:,j]
        total=m.sum(1)
        use=total>0
        if use.any():boot.append((m[use]@v.to_numpy())/total[use,None])
    assert boot
    bs=np.concatenate(boot)
    avg=v.mean()
    lo,hi=np.quantile(bs,[.025,.975],axis=0)
    return [dict(panel=panel,match=group,measure=k,people=n,people_pairs=n_pairs,valid=len(bs),
             value=avg[k],lo=lo[j],hi=hi[j])for j,k in enumerate(v.columns)]


def run():
    baseline=pd.read_csv(ROOT/'results/S648/seal.csv').set_index('panel')
    assert set(baseline.index)==set(TAGS)
    results=[];coverage=[];check=[];pairs=[];board=[]
    for g in TAGS:
        f=SRC/(g+'.npz')
        assert digest([f])==baseline.loc[g,['files','size','sha256']].to_dict()
        with np.load(f,allow_pickle=False)as z:u=dict(z)
        d={k:u.pop(k)for k in ['person','phase','position','target','design']}
        ans,data=audit(**d,predictions=u)
        first=d['design'][:,0].astype(float)
        check+=original_check(g,d['target'],d['person'],dict(**u,first=first/first.sum(1,keepdims=True)))
        for match in data:
            q=ans[match]
            rec=dict(panel=g,match=match,n=ans['persons'],commands=ans['commands'],K=ans['options'],
                     **{k:v for k,v in q.items()if k!='means'})
            coverage.append(rec)
            pairs.extend(dict(panel=g,match=match,**v)for v in data[match])
            results+=summarize(g,match,ans['persons'],data[match])
            if match=='position':
                m=q['means']
                assert q['records']==ans['commands'] and q['people_pairs']==ans['persons']*(ans['persons']-1)//2
                assert abs(m['copy']+m['support']-1.)<EPS
                board.append(dict(**rec,**m))
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(pairs).to_csv(OUT/'person_pairs.csv',index=False)
    tab(648,'coverage',coverage);tab(648,'estimates',results);tab(648,'raw',check);tab(648,'position',board)
    print(pd.DataFrame(board)[['panel','n','commands','copy','support','rotated_support',
         'first_own','first_excess','eeg_own','eeg_excess','joint_excess']].round(5).to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='seal':make()
    elif sys.argv[1]=='score':run()
    else:raise ValueError('Specify seal or score')
