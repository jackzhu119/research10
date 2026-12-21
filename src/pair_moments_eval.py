"""S143. Task-transfer and participant evaluation of past-only pair adaptation."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from stats_common import describe,holm
from local_balance import segments
from multisite_source import sha
from order_evidence import decisions,performance
from order_evidence_eval import score
from pair_moments import predict,decompose
from yang_eval import MODEL

PRIMARY=('PhysioNet','Execution','ZJU')
OTHERS=('HUST','Pan')
def read(base,k):
    t=pd.read_csv(base/k/'receipts.csv')
    out={}
    for row in t.itertuples():
        if row.dataset not in PRIMARY+OTHERS:continue
        f=base/k/row.file
        assert sha(f)==row.sha256 and f.stat().st_size==row.bytes
        assert (row.dataset,row.person) not in out
        out[row.dataset,row.person]=f
    return out

def streams(base,mov):
    model=base/'Order139'/'model.npz'
    assert sha(model)==MODEL
    with np.load(model) as m:
        scale,beta=m['external'];coef=beta/scale
    for group in [base,mov]:
        small=read(group,'Order139');wide=read(group,'Wide140')
        assert sorted(small)==sorted(wide)
        for (ds,p),f in wide.items():
            with np.load(f) as b,np.load(small[ds,p]) as a:
                v={k:a[k] for k in ('y','visit','run','phase','index','flag','event')}
                for k,u in v.items():np.testing.assert_array_equal(u,b[k])
                broad=b['scores'][:,:,:,b['heads'].tolist().index('ea_mdm')]
                core=a['x']
                np.testing.assert_allclose(core@coef,a['score'],atol=1.e-10,rtol=1.e-10)
            yield ds,p,v,core,coef,broad

def one(ds,p,v,core,coef,broad,folder):
    scores=[];me=[];allvals=[];runs=list(segments(v,'run'));names=[]
    for fold,h in enumerate([core,*broad]):
        head='core' if fold==0 else 'ea_mdm'
        x,w=decompose(head,h,coef)
        z,slot=predict(x,w,runs)
        if fold:
            np.testing.assert_array_equal(slot,prev_slot)
            assert list(z)==names
        else:prev_slot=slot;names=list(z)
        allvals.append(np.stack(list(z.values())))
        if ds=='Execution':
            for entry in score(ds,p,v,z['single']):
                if entry['scope']!='donor':me.append(dict(head=head,fold=fold,**entry))
        for name,value in z.items():
            pred=decisions(value)
            a={'all':slot>=0,'first':slot%2==0,'second':slot%2==1,
                 'after_two_first':(slot%2==0)&(slot>=4),'after_two_second':(slot%2==1)&(slot>=4)}
            if ds=='ZJU':
                for s in ['calibration','feedback']:a[s]=v['phase']==s
            for who,mask in a.items():
                if not mask.any():continue
                scores.append(dict(dataset=ds,person=p,head=head,fold=fold,scope=who,method=name,
                                   **performance(v['y'][mask],pred[mask])))
    file=folder/f'{ds}-{p:03}.npz'
    np.savez_compressed(file,slot=slot,names=names,methods=['core']+['ea_mdm']*5,scores=np.stack(allvals),**v)
    return scores,me,dict(dataset=ds,person=p,file=file.name,sha256=sha(file),bytes=file.stat().st_size)

def summarize(records,dest,suffix=''):
    keys=['dataset','head','scope','method']
    t=pd.DataFrame(records)
    person=t.groupby(keys+['person']).mean(numeric_only=True).reset_index()
    g=person.groupby(keys);tab=g[['ba','accuracy','right_pct']].mean()
    tab['events']=g.events.sum();tab['n']=g.person.size();tab['defined']=g.ba.count()
    tab.to_csv(dest/('scores'+suffix+'.csv'))
    rows=[]
    for (ds,head,scope),a in person.groupby(keys[:3]):
        z=a.pivot(index='person',columns='method',values='ba')
        if suffix:
            if scope=='all':contrasts=[('pair','single')]
            else:contrasts=[('difference','single'),('difference','previous')]
        else:
            contrasts=[('center','pair'),('center','single'),('pair','single')]+[(h,'center') for h in ('eigen','apply','uncorrected','broken')]
        for new,ref in contrasts:
            isprimary=(not suffix and ds in PRIMARY and head=='ea_mdm' and (scope,new,ref) in
                [('first','center','single'),('second','eigen','center')])
            x=(z[new]-z[ref]).dropna()
            if len(x)<2:continue
            rows.append(dict(dataset=ds,head=head,scope=scope,method=new,control=ref,
                             primary=isprimary,**describe(x)))
    out=pd.DataFrame(rows);key=out.primary
    if not suffix:
        assert key.sum()==6
        out.loc[key,'holm']=holm(out.loc[key,'p'])
    else:
        key=(out.scope!='shifted')&(out['head']=='ea_mdm')
        out.loc[key,'holm_secondary']=holm(out.loc[key,'p'])
    out.to_csv(dest/('effects'+suffix+'.csv'),index=False)
    print(out[key].drop(columns=['head','primary','median','sd','tied','loo_min','loo_max','p']).round(5).to_string(index=False))
    print(tab.xs(('ea_mdm','all'),level=('head','scope')).ba.unstack().round(3).to_string())

def run(base,mov,folder,dest):
    folder.mkdir(parents=True,exist_ok=True);dest.mkdir(exist_ok=True,parents=True)
    a=[];b=[];t=[]
    for ds,p,v,x,w,h in streams(base,mov):
        r,m,f=one(ds,p,v,x,w,h,folder)
        a+=r;b+=m;t.append(f)
    pd.DataFrame(t).to_csv(folder/'receipts.csv',index=False)
    summarize(a,dest);summarize(b,dest,'_execution')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
