"""S605. Seal maximin decisions at every complete rotation without test labels."""
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from likelihood_inputs import SAMPLES,S601,S602,LOW,signature as source
from board_records import signature as board_seal
from guard_forecast import OUT as LEGACY,signature as original
from unlit_forecast import signature as s601_seal
from board_predict import signature as s602_seal
from negative_likelihood import compare,winner
from rotation_decomposition import save
from typing_packets import digest

OUT=BASE/'s605out'


def panels():
    for r in pd.read_csv(S601/'fits.csv').itertuples():
        head='shrink32'if r.panel=='Lee'else'oas'
        key=f'{r.key}_0_{head}_native.npz'
        with np.load(LEGACY/'scores'/key)as q:
            previous=q['scores'][0]
        with np.load(S601/'packs'/(r.key+'.npz'))as z:
            data=dict(z)
        yield dict(key=r.key,panel=r.panel,person=r.person,visit=r.visit,setting=0),data,previous
    for r in pd.read_csv(S602/'log.csv').itertuples():
        f=r.key+'.npz'
        with np.load(S602/f)as z:data=dict(z)
        with np.load(LOW/f)as z:
            data.update({j:z[j][-r.n:]for j in ['tick','table','side','far']})
        yield dict(key=r.key,panel=r.panel,person=r.person,visit=r.run,setting=r.setting),data,data['regular']


def one(info,pack,previous):
    with np.load(SAMPLES/(info['key']+'.npz'))as z:
        rate=int(z['rate']);period=int(z['period'])
        direct=z['scores']
    n,r=direct.shape
    assert previous.shape==direct.shape==pack['scores'].shape
    values=[];nums=[]
    for i in range(n):
        a=pack['table'][i]
        s=np.stack([direct[i],previous[i]])
        p,c=compare(a,pack['tick'][i],rate,period,pack['side'][i],
                    pack['far'][i],s,pack['scores'][i])
        assert c[-1]==np.sum(pack['number'][i].min(1)>0)
        if not pack['active']:
            np.testing.assert_equal(p[:,:,0],p[:,:,1]);c[:]=0
        # Independent direct winners at each equal-exposure budget.
        z=np.einsum('ir,rk->rik',s,a).cumsum(0)[period-1::period]
        np.testing.assert_equal(p[:,:,0],winner(z))
        # Independent full maximin from the previously sealed pair margins.
        L,R=np.triu_indices(36,1)
        d,e=pack['number'][i].T
        add=2*d*e/np.maximum(1,d+e)*pack['margin'][i]
        m=np.zeros((36,36))
        m[L,R]=add;m[R,L]=-add
        g=z[-1,:,None,:]-z[-1,:,:,None]-m
        g[:,np.arange(36),np.arange(36)]=-np.inf
        np.testing.assert_equal(winner(-g.max(2)),p[-1,:,1])
        values.append(p);nums.append(c)
    values=np.stack(values);nums=np.stack(nums)
    assert values.shape==(n,r//period,2,2,36)
    distinct=np.any(values[:,:,:,0]!=values[:,:,:,1],axis=-1)
    assert not distinct[nums==0].any()
    save(OUT/'decisions'/(info['key']+'.npz'),credits=values,support=nums)
    return dict(**info,n=n,rotations=r//period,period=period,decisions=n*r//period,
            comparisons=nums.size*630,pairs=int(nums.sum()),supported=int((nums>0).sum()),
            local_changed=distinct[:,:,0].sum(),legacy_changed=distinct[:,:,1].sum())


def signature():
    return digest([OUT/'record.csv',*(OUT/'decisions').glob('*.npz')])


def run():
    for reader,path in [(source,'S605/direct'),(board_seal,'S602/inputs'),(original,'S596/seal'),
                        (s601_seal,'S601/seal'),(s602_seal,'S602/seal')]:
        assert reader()==pd.read_csv(ROOT/('results/'+path+'.csv')).iloc[0].to_dict()
    records=[]
    for item in panels():records.append(one(*item))
    d=pd.DataFrame(records)
    assert len(d)==326 and d.n.sum()==5324 and d.key.nunique()==326
    d.to_csv(OUT/'record.csv',index=False)
    t=d.groupby('panel').agg(people=('person','nunique'),commands=('n','sum'),
             decisions=('decisions','sum'),pairs=('pairs','sum'),comparisons=('comparisons','sum'),
             supported=('supported','sum'),local_changed=('local_changed','sum'),legacy_changed=('legacy_changed','sum'))
    tab(605,'coverage',t.reset_index());tab(605,'seal',[signature()])
    print(t.to_string());print(signature())


if __name__=='__main__':run()
