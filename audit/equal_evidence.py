"""Compare actual and crossed scores while retaining complete recipients."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np,pandas as pd
from layout_equal import (BASE,ROOT,tab,verify,sequence,name,save,seal,digest,OUT as J)
from fixed_layouts import OUT as O, PAIRS,CAPS
from panel_clock import truth,inputs
from role_transport import FIELDS,estimate
from layout_readout import paired,correct
from scipy.stats import binomtest

OUT=BASE/'s759paired'
PAIRS={**PAIRS,'J':[('PB','RC')]}
CAPS={**CAPS,'J':[68]}
GROUPS=['J','L','A']


def source(g):
    verify(g)
    phase='Train'if g=='J'else'Test'
    panel,num,subset=(J,757,None)if g=='J'else(O,758,'Test')
    assert seal(g,panel,subset)==pd.read_csv(ROOT/f'results/S{num}/seal_{g}.csv').to_dict('records')[0]
    people=defaultdict(lambda:defaultdict(list))
    for a in sequence(g,phase):
        with np.load(name(a,panel))as z:
            assert z['head'][0]=='common'
            margin=z['margins'][0];keep=z['keep'];probs=z['decision'][0]
        y,flags=truth(a)
        u=inputs(a);m=u['mask'][keep];j=u['trial'][keep]
        np.testing.assert_array_equal(m[np.arange(len(m)),y[j]],flags[keep])
        for k,r in enumerate(y):
            p=j==k
            people[a['person']][a['condition']].append((margin[p],m[p],int(r),probs[p,r]))
    tasks=[]
    for i,v in people.items():
        for j,((one,zero),cap)in enumerate(zip(PAIRS[g],CAPS[g])):
            assert len(v[one])==len(v[zero])==(36 if g=='A'else 30)
            tasks.append((g,i,j,cap,v[zero],v[one]))
    assert len(tasks)=={'J':20,'A':26,'L':22}[g]
    return tasks


def file(g,i,j):
    return OUT/g/f'{i:03d}-{j}.npz'


def run(task):
    g,i,j,cap,ref,active=task
    result=[];sizes=[];count=[];target=[]
    for k,(x,y)in enumerate(zip(ref,active)):
        def trim(z):
            s,m,r,p=z
            assert len(s)==len(m)==len(p)>=cap
            return s[:cap],m[:cap],r
        a=trim(x);b=trim(y)
        u,v=estimate(a,b,seed=[759,GROUPS.index(g),i,j,k])
        assert v.min()>0
        np.testing.assert_allclose(u[:,8],x[3][cap-1],rtol=0,atol=1e-14)
        np.testing.assert_allclose(u[:,9],y[3][cap-1],rtol=0,atol=1e-14)
        result.append(u);sizes.append(v)
        count.append([a[1][:,a[2]].sum(),b[1][:,b[2]].sum()])
        target.append(int(a[2]==b[2]))
    save(file(g,i,j),data=result,matched=sizes,original=count,same_target=target,fields=FIELDS)


def body(g):
    tasks=source(g)
    with ProcessPoolExecutor(3)as pool:list(pool.map(run,tasks))
    paths=[file(g,i,j)for _,i,j,*_ in tasks]
    tab(759,'seal_'+g,[dict(pairs=sum(len(v[4])for v in tasks),batches=16,draws=4096,**digest(paths))])
    print('complete',g,len(paths),sum(len(v[4])for v in tasks),flush=True)


def pvalue(x):
    w=int(sum(x>1.e-12));l=int(sum(x< -1.e-12))
    return binomtest(w,w+l).pvalue if w+l else 1.


def summarize(groups):
    primary=[];summary=[];stability=[];validation=[]
    for g in groups:
        paths=sorted((OUT/g).glob('*.npz'))
        z=pd.read_csv(ROOT/('results/S759/seal_'+g+'.csv')).iloc[0].to_dict()
        assert digest(paths)=={k:z[k]for k in ('files','size','sha256')}
        for j,((one,zero),n)in enumerate(zip(PAIRS[g],CAPS[g])):
            values=[];available=[];retained=[];same=[]
            for f in paths:
                if not f.name.endswith(f'-{j}.npz'):continue
                with np.load(f)as t:
                    assert tuple(t['fields'])==FIELDS
                    values.append(t['data']);available.append(t['original']);retained.append(t['matched'])
                    same.append(t['same_target'])
            v=np.stack(values);k=np.stack(available);m=np.stack(retained)
            assert v.shape==(len(values),k.shape[1],16,len(FIELDS))
            assert (m[:,:,1]==k.min(2)).all() and (m[:,:,0]==n-k.max(2)).all()
            h=v.mean(1)
            meta=dict(panel=g,condition=one,reference=zero,budget=n,people=len(v),
                      pairs=len(v)*k.shape[1],matched_labels=np.sum(same),positive_0=k[:,:,0].mean(),
                      positive_1=k[:,:,1].mean(),kept=m.sum(2).mean(),minimum=m.sum(2).min())
            eps=abs(v[:,:,:,1:5].sum(3)-v[:,:,:,0]).max()
            assert eps<1.e-12
            validation.append(dict(**meta,identity=eps))
            summary.append(dict(**meta,**dict(zip(FIELDS,h.mean((0,1))))))
            for key in FIELDS[:8]:
                a=h[:,:,FIELDS.index(key)]
                w=a.mean(1)
                r=paired(w,759)
                vals=a.mean(0);se=vals.std(ddof=1)/np.sqrt(len(vals))
                d0,d1=a[:,:8].mean(1),a[:,8:].mean(1)
                switch=np.sum((np.sign(d0)!=np.sign(d1)))
                rec=dict(panel=g,layout=one,reference=zero,metric=key,batch_se=se,
                         half1=d0.mean(),half2=d1.mean(),sign_switch=switch,**r)
                if key in ['geometry','design']:
                    primary.append(dict(**rec,p_first=pvalue(d0),p_second=pvalue(d1)))
                rec.pop('p');stability.append(rec)
    if set(groups)==set(GROUPS):
        assert len(primary)==10
        correct(primary)
        for k in ('first','second'):
            temp=[dict(p=r['p_'+k])for r in primary];correct(temp)
            for u,t in zip(primary,temp):u['holm_'+k]=t['holm']
        for key,v in [('primary',primary),('components',summary),('repetition',stability),
                      ('checked',validation)]:tab(759,key,v)
        print(pd.DataFrame(primary)[['panel','layout','metric','change','lo','hi','wins','losses','holm',
                                     'holm_first','holm_second','sign_switch']].round(6).to_string(index=False))
    print(pd.DataFrame(summary)[['panel','condition','reference','kept','positive_0','positive_1',
        'actual','placement','counts','geometry','source','design','from_zero','from_one']].round(5).to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='score':summarize(GROUPS)
    else:
        for g in sys.argv[1:]:body(g)
        summarize(sys.argv[1:])
