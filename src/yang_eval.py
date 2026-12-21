"""S142b. Independent SHU static transfer, no schedule selection or fitting."""
from pathlib import Path
import pandas as pd
import numpy as np
import sys
from multisite_source import sha
from order_evidence import features,Margin
from order_evidence_eval import score
from local_balance import segments,diagnose
from cross_site import all_subjects
from schedule_audit import one
from stats_common import describe,holm

def time_check(base):
    data={}
    for ds,p,v in all_subjects(base):
        for day in np.unique(v['visit']):
            visit=v['visit']==day
            if v['flag'][visit].any():continue
            y=v['y'][visit]
            data.setdefault((ds,int(day)),{})[p]=y
    t=pd.DataFrame(sum([one((k,v,142000+i,512)) for i,(k,v) in enumerate(sorted(data.items()))],[]))
    rows=[]
    for (ds,k),q in t.groupby(['dataset','method']):
        p=q.groupby('person').mean(numeric_only=True)
        e=describe(p.ba)
        rows.append(dict(dataset=ds,method=k,n=len(p),visits=len(q),events=q.events.sum(),ties=q.tied.sum(),
            ba=e['estimate'],lo=e['lo'],hi=e['hi'],accuracy=p.accuracy.mean(),rotated=p['shift'].mean(),
            difference=p.change.mean(),rotations=512))
    return pd.DataFrame(rows)

def summarize(t,checks,design,dest):
    g=t.groupby(['dataset','subset','scope','method'])
    table=g[['events','correct']].sum()
    table['people']=g.person.nunique();table['defined']=g.ba.count()
    for a in ['ba','accuracy','right_pct']:table[a]=g[a].mean()
    table.to_csv(dest/'scores.csv')
    c=checks.groupby('dataset')
    q=c[['sessions','trials','missing','incomplete','removed']].sum()
    q['max_flip_error']=c.flip_error.max()
    q.to_csv(dest/'feature_check.csv')
    columns=['streams','n','pairs','opposite','bad','offset','shifted','odd','perfect_prefix','exact']
    r=design.groupby(['dataset','subset'])[columns].sum()
    r['opposite_rate']=r.opposite/r.pairs;r['shifted_rate']=r['shifted']/r.offset
    r.to_csv(dest/'structure.csv')
    effects=[]
    for (ds,subset,scope),v in t.groupby(['dataset','subset','scope']):
        z=v.pivot(index='person',columns='method',values='ba')
        name='pair' if scope=='all' else 'difference'
        for ref in sorted(set(z)-{name}):
            primary=(scope in ['second','all'] and subset=='intact')
            shift=(z[name]-z[ref]).dropna()
            if len(shift)<2:continue
            effects.append(dict(dataset=ds,subset=subset,scope=scope,baseline=ref,primary=primary,**describe(shift)))
    s=pd.DataFrame(effects);assert s.primary.sum()==6
    s.loc[s.primary,'holm']=holm(s.loc[s.primary,'p'])
    s.to_csv(dest/'effects.csv',index=False)
    print(r.round(5).to_string())
    print(table.xs('intact',level='subset').ba.unstack().round(3).to_string())
    print(s[s.primary][['dataset','scope','baseline','n','estimate','lo','hi','positive','negative','holm','sign_p']].round(7).to_string(index=False))

def run(base,model_path,folder,dest):
    folder.mkdir(parents=True,exist_ok=True);dest.mkdir(parents=True,exist_ok=True)
    schedule=time_check(base)
    schedule.to_csv(dest/'schedule.csv',index=False)
    print(schedule[['dataset','method','visits','ba','rotated']].round(4).to_string(index=False))
    if sha(model_path)!=MODEL:raise ValueError('Unexpected S139 readout')
    with np.load(model_path,allow_pickle=False) as z:model=Margin(*z['external'])
    records=[];rec=[];structure=[];receipts=[]
    for ds,p,v in all_subjects(base):
        x,count=features(v['wave'])
        mirror,_=features(v['wave'][:,::-1])
        residual=np.max(np.abs(x+mirror))
        if residual>1.e-7:raise ArithmeticError
        del v['wave']
        groups=list(segments(v,'run'))
        assert len(groups)==15 and all(np.all(v['flag'][k]==v['flag'][k[0]]) for k in groups)
        rec.append(dict(dataset=ds,person=p,sessions=len(np.unique(v['visit'])),trials=len(x),
                   missing=count.sum(),incomplete=sum(int(v['flag'][k[0]]) for k in groups),
                   removed=v['flag'].sum(),flip_error=residual))
        v['x']=x;v['score']=model.predict(x)
        f=folder/f'{ds}-{p:03}.npz'
        np.savez_compressed(f,**v)
        receipts.append(dict(dataset=ds,person=p,file=f.name,sha256=sha(f),bytes=f.stat().st_size))
        for subset,keep in [('intact',~v['flag']),('stored',np.ones(len(x),bool))]:
            w={k:h[keep] for k,h in v.items()}
            for k in segments(w,'run'):
                structure.append(dict(dataset=ds,subset=subset,**diagnose(w['y'][k])))
            records.extend(dict(subset=subset,**a) for a in score(ds,p,w,w['score']))
    pd.DataFrame(receipts).to_csv(folder/'receipts.csv',index=False)
    summarize(*map(pd.DataFrame,[records,rec,structure]),dest)
MODEL='d2dda347b401afa51dddf36466ce2ee5cc506e7820a03a6763e955250bb7b45e'
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
