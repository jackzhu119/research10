"""S619-620. Score all candidate hypotheses before evaluating the recorded target."""
import numpy as np
import pandas as pd
from likelihood_forecast import (BASE,ROOT,tab,panels,original,s601_seal,s602_seal,
                                  signature as s605_seal,OUT as S605,save,digest)
from speller_blind import OUT as S585,seal as s585_seal,OB,name
from flash_certificate import split,score,geometry,witness
from negative_likelihood import winner
from spatial_speller import original as proposed,maps
from openbmi_table import codebook

OUT=BASE/'s619blind'
ARMS=['eeg','prior','joint','visible','null','minimal']


def source_check():
    for reader,label in [(s605_seal,'S605/seal'),(s601_seal,'S601/seal'),(s602_seal,'S602/seal'),
                         (original,'S596/seal'),(s585_seal,'S585/blind')]:
        assert reader()==pd.read_csv(ROOT/f'results/{label}.csv').iloc[0].to_dict()


def verify_example(a,m):
    c=a.astype(int)
    p=int(c[:,0].sum())
    d=p-c.T@c
    np.fill_diagonal(d,p+1)
    y,b=np.unravel_index(d.argmin(),d.shape)
    assert y!=b and d[y,b]==m
    q=score(a,witness(a,y,b,'rank'))
    assert q['loss2'][y]==q['loss2'][b]==m*m
    assert q['rank'][y]==q['rank'][b]==q['rank'].max()
    if m:
        q=score(a,witness(a,y,b,'sum'))
        assert q['loss2'][y]==2*m and q['raw'][y]<q['raw'][b]


def design():
    items=[('Lee',codebook())]
    for mode in ['sides','all']:
        c=proposed(mode)
        for j in maps(mode):
            assert len(np.unique(j))==36
            assert np.all(np.sort(geometry(c[:,j])[1])==np.sort(geometry(c)[1]))
        items.append((mode,c))
    rows=[]
    for label,b in items:
        for k in range(1,6):
            a=b[:k*12]
            p,m,raw,rank=geometry(a)
            verify_example(a,m.min())
            n=p*(len(a)-p)
            rows.append(dict(layout=label,sequences=k,slots=len(a),pairs=n,minimum_only=int(m.min()),
                         min_hamming=int(2*m.min()),aliases=int((m==0).sum()),
                         sum_nonstrict_cost=raw.min()/2,rank_nonstrict_cost=rank.min()/2,
                         raw_auc_for_guarantee=1-raw.min()/(2*n),rank_auc_for_guarantee=1-rank.min()/(2*n)))
    tab(620,'implication',rows)
    print(pd.DataFrame(rows).query('sequences==5').to_string(index=False),flush=True)


def dissect(a,x,offset):
    # Both vectors are specified without target roles.
    visible,other,rank=split(a,np.stack([x,offset]))
    z=np.stack([x,offset,x+offset,x+visible[1],x+other[1],visible[0]])
    result=score(a,z)
    raw=result['raw']
    rawdelta=np.stack([raw[0]-raw[4],raw[0]-raw[5],raw[2]-raw[3]])
    err=float(np.ptp(rawdelta,axis=1).max())
    assert err<1.e-9
    credit=winner(raw)
    np.testing.assert_array_equal(credit[[0,0,2]],credit[[4,5,3]])
    centered=offset-offset.mean()
    energy=(visible[1]@visible[1])/(centered@centered) if np.ptp(offset)>0 else np.nan
    normerr=abs((other*visible).sum(1)).max()
    if energy==energy:assert -1.e-10<=energy<=1+1.e-10
    return dict(rank=rank,slots=len(a),energy=energy,common_residual=err,orthogonal_err=normerr),dict(
            positions=credit,flash=result['auc'],margins=raw-raw.mean(1,keepdims=True))


def evaluate(meta,pack,previous):
    e=meta['panel']in ('Lee','als')
    if e:
        if meta['panel']=='Lee':
            key=name(OB,meta['person'],meta['visit'],'test')
            with np.load(S585/key)as z:
                np.testing.assert_allclose(previous,z['shrink32'],rtol=0,atol=1.e-12)
                b=z['personal']
        else:
            b=pack['prior']
            np.testing.assert_allclose(pack['joint'],previous+b,rtol=0,atol=1.e-12)
    values=[];checks=[]
    for a,x in zip(pack['table'],previous):
        assert a.shape==(len(x),36)
        info={}
        z=score(a,x)
        g=dict(decision=winner(z['raw']),rank_choice=winner(z['rank']),auc=z['auc'],
              loss2=z['loss2'],bound_sum=z['bound_sum'],bound_rank=z['bound_rank'],m=z['m'],
              p=int(a[:,0].sum()),f=len(x))
        if e:
            info,feature=dissect(a,x,b)
            g.update(feature)
            np.testing.assert_array_equal(g['decision'],g['positions'][0])
        values.append(g)
        checks.append(dict(**info,minimum=z['m'].min(),aliases=int((z['m']==0).sum())))
    allvalues={k:np.stack([o[k]for o in values])for k in values[0]}
    with np.load(S605/'decisions'/(meta['key']+'.npz'))as w:
        np.testing.assert_array_equal(allvalues['decision'],w['credits'][:,-1,1,0])
    save(OUT/'all'/(meta['key']+'.npz'),**allvalues)
    return [dict(**meta,trial=i,**c)for i,c in enumerate(checks)]


def signature():
    return digest([OUT/'log.csv',*(OUT/'all').glob('*.npz')])


def main():
    source_check()
    design()
    rows=[]
    for meta,pack,x in panels():rows.extend(evaluate(meta,pack,x))
    a=pd.DataFrame(rows)
    assert len(a)==5324 and a.key.nunique()==326 and not a.duplicated(['key','trial']).any()
    a.to_csv(OUT/'log.csv',index=False)
    tab(619,'seal',[signature()])
    q=a.groupby('panel',as_index=False).agg(people=('person','nunique'),commands=('key','count'),
           smallest=('minimum','min'),largest=('minimum','max'),aliases=('aliases','sum'))
    tab(620,'design',q)
    s=a[a['rank'].notna()].groupby('panel',as_index=False).agg(files=('key','nunique'),commands=('key','count'),
        first_rank=('rank','min'),last_rank=('rank','max'),slots=('slots','max'),centered_energy_visible=('energy','mean'),
        worst_parity=('common_residual','max'),worst_orthogonality=('orthogonal_err','max'))
    tab(619,'projection',s)
    print(q.to_string(index=False),s.to_string(index=False),sep='\n',flush=True)


if __name__=='__main__':main()
