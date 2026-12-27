"""S499. Frozen designs and scores, comparison-level audit without refitting."""
import numpy as np
import pandas as pd
from collections import defaultdict
from itertools import permutations
from scipy.optimize import linprog
from first_order import BASE,LCD,tab
from appliance_eeg import collect,interval,idx
from p3_exposure import NAMES,ground,target,means,OUT as EXP
from blind_bags import panel
from brainform_raw import K,F
from keyboard_balance import closed_form
from reciprocal_auc import audit,reciprocal,fixed_auc
from prompt_calibration import ACQ,PEOPLE,REPEATS,DATA as CAL,OUT as LDA
from rotation_decomposition import save

OUT=BASE/'s499out'


def independent_lp():
    rng=np.random.default_rng(499)
    summary=[]
    for n in range(2,6):
        bases=[]
        for rank in permutations(range(n)):
            f=np.array(rank)
            bases.append(np.sign(f[:,None]-f[None,:]).ravel())
        A=np.stack(bases);worst=[];equality=[]
        for _ in range(32):
            w=rng.integers(0,20,(n,n))/7
            y=linprog(-np.ones(n*n),A_eq=A,b_eq=np.zeros(len(A)),
                   bounds=list(zip(np.zeros(n*n),w.ravel())),method='highs')
            if not y.success:raise ValueError(y.message)
            v=reciprocal(w)[0]
            worst.append(abs(v.sum()+y.fun));equality.append(np.max(abs(v.ravel()-y.x)))
        assert max(worst)<1.e-9 and max(equality)<1.e-9
        summary.append(dict(n=n,graphs=len(worst),rank_constraints=len(A),mass_gap=max(worst),weight_gap=max(equality)))
    return summary


def noble():
    for ch in ACQ:
        for rep in REPEATS:
            word=[];runs=[]
            for who in PEOPLE:
                prefix=f'{ch}_{rep}_'
                with np.load(CAL/f'test-{who:02d}.npz')as z:
                    bits=z[prefix+'y'].reshape(5,-1)
                    codes=z[prefix+'physical'].reshape(5,-1)
                with np.load(LDA/f'wave-{who:02d}.npz')as z:signal=z[prefix+'flash'].reshape(5,-1)
                ids=np.arange(12)
                weight=np.array([[b[c==i].mean()for i in ids]for b,c in zip(bits,codes)])
                assert np.isin(weight,[0,1]).all()and (weight.sum(1)==2).all()
                word.append(weight)
                runs.append((bits,codes,signal))
            for i,who in enumerate(PEOPLE):
                donor=np.delete(np.stack(word),i,axis=0).mean(0)
                b,c,x=runs[i];p=donor.mean(0)
                for level in ['display','position_and_display']:
                    packets=[]
                    for j in range(5):
                        state=c[j]if level=='display'else c[j]+12*j
                        packets.append((b[j],state,dict(wave=x[j],prior=p[c[j]],position=donor[j,c[j]])))
                    yield 'Noble',level,who,str(ch)+'_'+str(rep),packets


def appliance():
    for label in ('LCD','BS'):
        k=4 if label=='LCD'else 6
        units=[];slot=[];answer=[]
        for g in (LCD if label=='LCD'else ['BS']):
            v=collect(g,['person','digits','order','cue','key'],'s379features')
            with np.load(BASE/f's462features/{g}.npz')as z:
                np.testing.assert_array_equal(v.key,z['key'])
                np.testing.assert_array_equal(v.digits-1,z['code'])
            routed=np.take_along_axis(v.digits-1,v.order.argsort(axis=1),axis=1)
            assert np.all(np.sort(routed[:,:k],1)==np.arange(k))
            slot.append(routed[:,:k].argsort(axis=1))
            units.extend([g+'_%02d'%j for j in v.person])
            answer.append(v.cue-1)
        u=np.asarray(units);slots=np.vstack(slot);y=np.concatenate(answer)
        with np.load(BASE/f's462out/{label}.npz')as f:
            np.testing.assert_equal(f['person'],u)
            np.testing.assert_equal(f['y'],y)
            z={q:f[q]for q in ['eeg','schedule_real','joint_real']}
        truth=slots[np.arange(len(y)),y]
        for p in sorted(set(u)):
            prior=np.bincount(truth[u!=p],minlength=k)
            pack=[]
            for j in np.flatnonzero(u==p):
                state=slots[j]
                pred={name:score[j]for name,score in z.items()}
                pred.update(first=(state==0).astype(float),prior=prior[state])
                pack.append((np.arange(k)==y[j],state,pred))
            yield label,'first_slot',p,'all',pack


def brainform():
    participants=defaultdict(list)
    primary,_=panel()
    for a in primary.itertuples():
        with np.load(F/a.archive/('%03d.npz'%a.idx))as v:y=v['trigger'][:,2]==1
        with np.load(BASE/'s484out'/K/(a.source+'.npz'))as g:
            x=g['erp'];np.testing.assert_array_equal(y,g['Y'])
        for bits,score in zip(y.reshape(-1,10),x.reshape(-1,10)):
            t=np.arange(10)
            participants[a.unit].append((bits,t,dict(wave=score,first=(t==0).astype(float))))
    for k,v in participants.items():yield 'BrainForm','cycle_position',k,'all',v


def blocks():
    for study,label in NAMES.items():
        lookup=ground(BASE,study)
        src=pd.read_csv(EXP/(label+'_cert.csv'))
        with np.load(EXP/(label+'_blind.npz'))as data:
            for j,v in enumerate(src.itertuples()):
                _,marks=lookup[v.subject]
                if len(marks)not in (200,210):continue
                p=str(j)+'_'
                q={k:data[p+k]for k in ['rows','letters','count','subject','logits']}
                assert str(q['subject'])==v.subject
                t=target(q,marks)
                waveform=means(q['logits'],q['letters'],2)
                assert len(t)==5
                tasks=[]
                for y,state,z in zip(t,q['count'],waveform):
                    assert state[y]==8
                    tasks.append((np.arange(5)==y,state,dict(wave=z,matches_eight=(state==8).astype(float))))
                yield label,'number_shown',v.subject,'all',tasks


def ordinal():
    for source in sorted((BASE/'s386out').glob('*.csv')):
        table=pd.read_csv(source)
        c=['person','number','y','k']
        a=table[table.model=='eeg'].sort_values(c)
        b=table[table.model=='ordinal'].sort_values(c)
        np.testing.assert_array_equal(a[c].to_numpy(),b[c].to_numpy())
        k=a.k.unique().item();id=np.arange(k)
        columns=['p'+str(j)for j in range(k)]
        U=a[columns].to_numpy(float);V=b[columns].to_numpy(float)
        np.testing.assert_allclose(U.sum(1),1);np.testing.assert_allclose(V.sum(1),1)
        tasks=[(id==y,id+int(n)*k,dict(wave=u,ordinal=v)) for y,n,u,v in zip(a.y,a.number,U,V)]
        yield source.stem,'position_and_id','pooled',a.person.nunique(),tasks


def one(example):
    label,scope,p,run,packets=example
    q=audit(packets)
    v=q['keep'];states=len(v)
    allfixed=[]
    if q['retained']>0:
        rng=np.random.default_rng(499)
        for order in [np.arange(states),rng.permutation(states),rng.integers(0,3,states)]:
            allfixed.append(abs(fixed_auc(v,order)-.5))
    gap=max(allfixed,default=np.nan)
    if allfixed and gap>1.e-12:raise ValueError('unbalanced indicator')
    base=dict(task=label,scope=scope,unit=p,run=run,packets=len(packets),covered=q['positive_support'],
              states=states,retention=q['retained'],acyclic=int(q['acyclic']),upper=q['upper'],max_fixed_error=gap)
    return [dict(**base,method=key,before=score,balanced=q['balanced'][key])for key,score in q['raw'].items()]


def summary():
    tab(499,'lp',independent_lp())
    rows=[]
    for loader in (noble,brainform,appliance,blocks,ordinal):
        for a in loader():rows.extend(one(a))
        print(loader.__name__,len(rows),flush=True)
    out=pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    out.to_csv(OUT/'support.csv.gz',index=False)
    support=[];readouts=[]
    for (task,scope),data in out.groupby(['task','scope']):
        r=data.drop_duplicates(['unit','run'])
        pooled=scope=='position_and_id'
        n=r.run.unique().item()if pooled else r.unit.nunique()
        base=dict(task=task,scope=scope,people=n,pools=len(r),packets=r.packets.sum(),
                 supported_pools=int((r.retention>0).sum()),supported_packets=r.covered.sum())
        d=r.groupby('unit')[['retention','upper']].mean()
        support.append(dict(**base,retention=d.retention.mean(),low=d.retention.min(),high=d.retention.max(),
                   bound=d.upper.mean(),attained=r.acyclic.sum(),max_null_error=r.max_fixed_error.max()))
        for method,b in data.groupby('method'):
            c=b.groupby('unit')[['before','balanced']].mean()
            for key,x in c.items():
                y=x.dropna().to_numpy()
                row=dict(**base,model=method,metric=key,scored_pools=b[key].count(),units=len(y) if not pooled else np.nan)
                val=dict(estimate=np.mean(y)if len(y)else np.nan,ci025=np.nan,ci975=np.nan)
                if not pooled and len(y):val.update(interval(y,idx(task,[0]*len(y),seed=499)))
                readouts.append(dict(**row,**val))
    tab(499,'certificates',support);tab(499,'auc',readouts)
    print(pd.DataFrame(support)[['task','scope','people','packets','supported_pools','supported_packets','retention','bound','attained']].round(4).to_string(index=False))


if __name__=='__main__':summary()
