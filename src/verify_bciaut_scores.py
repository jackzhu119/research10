"""Independent audit of BCIAUT held scores and real object decisions."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from bciaut_scores import OUT,MODES,SPLITS,METHODS,inputs,JOBS,name,VIEWS,check,reference
from first_order import ROOT,tab
from typing_packets import digest
from verify_bciaut_blind import basis
from verify_pooled_epochs import physical
from verify_native_bias import pairs
from appliance_eeg import idx,interval
from composition_scores import sign_test
from script_transfer import adjust


def verify():
    check()
    assert digest(list((OUT/'scores').glob('*.npz')))==pd.read_csv(ROOT/'results/S552/seal.csv').iloc[0].to_dict()


def order_objects(z,flash):
    """Only used after prediction, for scoring summed logits within object."""
    s=np.asarray(z)
    a=np.asarray(flash)
    if s.ndim!=2 or a.ndim!=1 or len(s)!=len(a)or len(a)%400!=0:
        raise ValueError('expected 50 complete BCIAUT blocks')
    ix=a.reshape(50,-1,8)
    if not np.array_equal(np.sort(ix,axis=2),np.broadcast_to(np.arange(8),ix.shape)):
        raise ValueError('invalid rotation')
    return np.take_along_axis(s.reshape(*ix.shape,-1),np.argsort(ix,axis=2)[:,:,:,None],axis=2)


def correct(x,t):
    """Fractional ties, no dependence on object numbering."""
    s=np.asarray(x)
    if s.ndim!=3 or not np.isfinite(s).all():raise ValueError('one column per model')
    hit=s==s.max(axis=1,keepdims=True)
    return hit[np.arange(len(t)),t]/hit.sum(axis=1)


def validate(z,tr,te,edges,y,coef):
    a,b=edges[:,:2].T
    touched=np.zeros(len(y),bool)
    touched[a[tr[b]&y[b]]]=True
    touched[b[tr[a]&y[a]]]=True
    t=y[tr];s=~touched[tr]
    cells=np.bincount(2*t.astype(int)+s,minlength=4)+.5
    beta=np.log(cells[0]*cells[3]/(cells[1]*cells[2]))if s.any()and (~s).any()else 0.
    assert abs(beta-coef)<1.e-12
    np.testing.assert_array_equal(z[:,0],~touched[te])
    return -beta*touched[te].astype(float)


def assess(job):
    p,v=job
    f=name(p,v)
    y,gap,graph,splits=inputs(p,v)
    data,t,g=basis(f)
    q=data[1];role=q['y'];bl=q['block']
    full=physical(t,353)
    a,b=full[:,:2].T
    meta=dict(person=p,visit=v,part='pilot'if p==1 else'held')
    safety=[];results=[]
    with np.load(OUT/'scores'/f)as z,np.load(VIEWS/f)as inputs0:
        primary=inputs0['test_x']@z['w']
        for split,part in splits.items():
            val=z[split]
            np.testing.assert_allclose(val[:,0],primary,rtol=1.e-11,atol=1.e-11)
            ix=part[gap:]
            h=0;planned=0;kept=0;links=0
            for j,fold in enumerate(np.unique(ix)):
                test=np.r_[np.zeros(gap,bool),ix==fold]
                if split=='official':
                    tr=np.arange(len(y))<gap
                else:
                    tr=(np.arange(len(y))>=gap)&~test
                planned+=tr.sum()
                if split=='purged':
                    e=graph['whole']['edges'][:,:2]
                    a1,b1=e.T
                    tr[np.r_[a1[test[b1]],b1[test[a1]]]]=False
                kept+=tr.sum()
                links+=int(np.sum(tr[a]&test[b])+np.sum(tr[b]&test[a]))
                np.testing.assert_array_equal(z[split+'_rows'][j],[tr.sum(),test.sum()])
                pred=val[test[gap:]]
                for k,mode in enumerate(MODES):
                    diff=validate(pred[:,1+2*k:3+2*k],tr,test,graph[mode]['edges'],y,z[split+'_beta'][j,k])
                    np.testing.assert_allclose(pred[:,2+2*k]-pred[:,0],diff,rtol=1.e-12,atol=1.e-12)
                h+=len(pred)
            assert h==len(val)
            safety.append(dict(**meta,split=split,planned=planned,kept=kept,crossing=links,
                 refit_error=float(z['refit_error']),bin_error=float(z['bin_error']),
                 beta=np.mean(z[split+'_beta'][:,0]),weight_err=float(z['err'])))
            (pooled,within),count=pairs(role,ix,bl,val)
            ordered=order_objects(val,q['flash'])
            first=correct(ordered[:,0],q['object'])
            full_score=correct(ordered.sum(1),q['object'])
            for k,method in enumerate(METHODS):
                results.append(dict(**meta,split=split,method=method,events=len(role),blocks=len(first),pairs=count[1],
                      auc=within[k],pooled=pooled[k],first=first[:,k].mean(),object_rate=full_score[:,k].mean(),
                      object_hits=full_score[:,k].sum(),gained=(full_score[:,k]>full_score[:,0]).sum(),
                      lost=(full_score[:,k]<full_score[:,0]).sum(),beta_shift=np.max(np.abs(val[:,k]-val[:,0]))))
    return results,safety


def summary(d,a):
    output=[];changes=[];tests=[]
    metrics=['auc','first','object_rate']
    for (stage,mode),s in d.groupby(['part','split']):
        by=s.groupby(['person','method'])[metrics].mean()
        boot=idx(stage,[0]*s.person.nunique(),seed=552)
        for method,v in s.groupby('method'):
            f=by.xs(method,level='method')
            rec=dict(part=stage,split=mode,method=method,people=len(f),visits=len(v),blocks=v.blocks.sum(),
                events=v.events.sum(),pairs=v.pairs.sum(),hits=v.object_hits.sum(),gained=v.gained.sum(),lost=v.lost.sum(),
                max_shift=v.beta_shift.max())
            for metric in metrics:
                r=interval(f[metric].to_numpy(),boot)
                rec[metric]=r['estimate']
                rec[metric+'_low']=r['ci025'];rec[metric+'_high']=r['ci975']
                if method=='eeg':continue
                other=.5 if metric=='auc'else .125
                x=f[metric]-(by.xs('eeg',level='method')[metric]if method.endswith('joint')else other)
                delta=x.to_numpy()
                pp,mm,pval=sign_test(delta)
                contrast=dict(part=stage,split=mode,method=method,metric=metric,n=len(f),positive=pp,negative=mm,
                             **interval(delta,boot))
                changes.append(contrast)
                if stage=='held'and mode=='event'and (method,metric)in [('whole_direct','auc'),('whole_joint','auc'),('whole_joint','object_rate')]:
                    tests.append(dict(**contrast,p_raw=pval))
            output.append(rec)
    protection=a.groupby(['part','split']).agg(people=('person','nunique'),visits=('visit','size'),planned=('planned','sum'),
        kept=('kept','sum'),raw_crossing=('crossing','sum'),beta=('beta','mean'),
        max_werr=('weight_err','max'),preservation=('bin_error','max'),refit=('refit_error','max')).reset_index()
    protection['fraction_kept']=protection.kept/protection.planned
    return pd.DataFrame(output),pd.DataFrame(changes),pd.DataFrame(tests),protection


def run(pilot=False):
    if not pilot:verify()
    rows=[];safety=[]
    with ProcessPoolExecutor(3)as pool:
        for k,(u,w)in enumerate(pool.map(assess,JOBS[:7]if pilot else JOBS),1):
            rows.extend(u);safety.extend(w)
            if k%35==0:print('checked',k,flush=True)
    d=pd.DataFrame(rows);a=pd.DataFrame(safety)
    output,changes,tests,protection=summary(d,a)
    print(output[output.method.isin(['eeg','whole_direct','whole_joint'])][['part','split','method','auc','first','object_rate']].round(6).to_string(index=False))
    print(protection[['part','split','raw_crossing','fraction_kept','preservation']].round(6).to_string(index=False))
    if not pilot:
        assert len(tests)==3
        tests['p_holm']=adjust(tests.p_raw)
        print(tests.round(6).to_string(index=False))
        tab(552,'scores',output);tab(552,'changes',changes);tab(552,'tests',tests);tab(552,'access',protection)
        d.to_csv(OUT/'visits.csv',index=False);a.to_csv(OUT/'access.csv',index=False)


if __name__=='__main__':run('pilot'in sys.argv)
