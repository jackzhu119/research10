"""S769. Study I fixed-script and native logged comparisons at 72 positions."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from transfer_clock import (BASE,ROOT,tab,eq,states,OUT)
from panel_clock import truth,inputs
from layout_readout import paired,compare,correct,read,means,aggregate,digest
from role_transport import FIELDS,estimate

SAVE=BASE/'s769read'


def tasks():
    people=defaultdict(lambda:defaultdict(list))
    for a in eq.sequence('I','Train'):
        if a['index']==116:continue
        with np.load(eq.name(a,OUT))as z:
            assert z['head'][0]=='common'
            margin=z['margins'][0];keep=z['keep'];probs=z['decision'][0]
        y,b=truth(a);u=inputs(a)
        m=u['mask'][keep];j=u['trial'][keep]
        np.testing.assert_array_equal(m[np.arange(len(m)),y[j]],b[keep])
        for k,r in enumerate(y):
            p=j==k
            assert p.sum()==116
            people[a['person']][a['condition']].append((margin[p],m[p],int(r),probs[p,r]))
    return [(i,r['CB'],r['PB'])for i,r in people.items()]


def one(job):
    i,base,pb=job
    assert len(base)==len(pb)
    rec=[];count=[];original=[];same=[]
    for j,(x,y)in enumerate(zip(base,pb)):
        u,v=estimate(x[:3],y[:3],seed=[759,3,i,0,j])
        np.testing.assert_array_equal(u[:,8],x[3][-1])
        np.testing.assert_array_equal(u[:,9],y[3][-1])
        assert v.min()>0
        rec.append(u);count.append(v)
        original.append([x[1][:,x[2]].sum(),y[1][:,y[2]].sum()])
        same.append(x[2]==y[2])
    assert np.abs(np.asarray(rec)[:,:,1:5].sum(2)-np.asarray(rec)[:,:,0]).max()<1.e-12
    eq.save(SAVE/f'person-{i:02d}.npz',data=rec,matched=count,original=original,
       same=same,labels=FIELDS)
    r=dict(person=i,pairs=len(base),kept=np.sum(count,1).mean(),
        target_cb=np.mean(original,0)[0],target_pb=np.mean(original,0)[1],same=sum(same))
    return r,np.mean(rec,0)


def main():
    assert states()==pd.read_csv(ROOT/'results/S769/seal.csv').iloc[0].to_dict()
    eq.verify('I');SAVE.mkdir(exist_ok=True)
    a=list(tasks())
    with ProcessPoolExecutor(3)as pool:recs,x=zip(*pool.map(one,a))
    total=sum(z['pairs']for z in recs)
    assert total==318 and len(recs)==13
    r=np.stack(x)
    d,e=read('I',OUT,exclude=(116,))
    assert d[d.phase=='Train'].file.nunique()==106
    assert (d.pause.dropna()==3.5).all()
    t=means(d,e)
    for k,j in [('actions',d),('people',t),('role',pd.DataFrame(recs))]:
        j.to_csv(SAVE/(k+'.csv'),index=False)
    issued=aggregate(d,t)
    tests=[];desc=[]
    for phase in ['Train','Test']:
        for head in ['common','CB','PB','counts']:
            a=t[(t.phase==phase)&(t['head']==head)]
            fields=['mean_prefix','last','auc','conditional_auc','within','recall','nflash','used']
            if phase=='Test':fields+=['logged','per_min','wrong_per_min','selection_latency','replicate']
            for name in fields:
                if a[name].notna().all():
                    z=compare(t,phase,head,name,'PB','CB',769)
                    if (head=='common'and
                        name in (['mean_prefix','last','auc']if phase=='Train'else['logged','per_min'])):
                        tests.append(z.copy())
                    z.pop('p');desc.append(z)
    comp=[]
    for j,key in enumerate(FIELDS):
        y=r[:,:,j]
        delta=y.mean(1)
        if key=='actual':
            q=t[(t.phase=='Train')&(t['head']=='common')].pivot(index='person',columns='condition',values='last')
            np.testing.assert_allclose(delta,[q.loc[u['person'],'PB']-q.loc[u['person'],'CB']for u in recs],atol=1.e-12)
        v=paired(delta,769)
        if key in ['geometry','design']:
            # Labels q00, q01, q10, q11 indexed by layout first, source second.
            if key=='geometry':
                left=r[:,:,[14,15]].mean()
                right=r[:,:,[12,13]].mean()
                np.testing.assert_allclose(left-right,delta.mean(),atol=1.e-13)
            else:
                left=right=np.nan
            tests.append(dict(phase='Train',intervention='PB',reference='CB',head='transport',
                metric=key,left=left,right=right,**v))
        v.pop('p')
        comp.append(dict(term=key,**v,batch_se=y.mean(0).std(ddof=1)/4,half_a=y[:,:8].mean(),
            half_b=y[:,8:].mean(),changed=np.sum(np.sign(y[:,:8].mean(1))!=np.sign(y[:,8:].mean(1)))))
    assert len(tests)==7
    correct(tests)
    for k,u in [('primary',tests),('summary',issued),('component',comp),('comparisons',desc),
        ('pairs',[dict(people=13,pairs=total,draws=4096,same=sum(t['same']for t in recs),
            retained=np.mean([v['kept']for v in recs]),positive_cb=np.mean([v['target_cb']for v in recs]),
            positive_pb=np.mean([v['target_pb']for v in recs]))]),
        ('readout',[digest(list(SAVE.glob('*')))])]:tab(769,k,u)
    print(pd.DataFrame(tests).round(6).to_string(index=False))
    print(pd.DataFrame(comp).iloc[:8][['term','change','half_a','half_b','wins','losses']].round(4).to_string(index=False))


if __name__=='__main__':main()
