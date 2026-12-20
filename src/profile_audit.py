"""S45. All native 2D recordings, including task/interior conflicts. No metadata edits."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from stream_input import ROOT,STEP,LAST
from inverse_data import process,Sufficient
from inverse_projection import edges,project,score
from controller import MAPS
from stieger_eeg import digest
from transport_replay import ledger
from mixed_evaluation import SENSORS

def profiles(split):
    q=pd.read_csv(ROOT/'results/S44/weights.csv')
    z=q[q.split==split]
    assert z.ties.eq(1).all()
    out={}
    for name,g in z.groupby('assignment'):
        g=g.sort_values('axis')
        order=np.argsort(g.source_axis.to_numpy())
        out[name]=(g[SENSORS].to_numpy()[order],np.eye(2)[order])
    assert len(out)==5
    return out

def by_native(base,source):
    files,triples=ledger(source)
    a=files[files.axis=='2D']
    assert len(a)==1125 and a.sha256.nunique()==len(a)
    states=triples[triples.axis=='2D'].set_index(['person','visit','task']).status.to_dict()
    used=[]
    for (p,v,task),g in a.groupby(['person','session','task']):
        g=g.sort_values('native_run')
        assert g.native_run.nunique()==len(g)
        if len(g)!=3:assert (p,v,task,len(g))==(9,2,'MIOSA',6)
        for part in range(len(g)//3):
            t=g.iloc[3*part:3*part+3]
            assert t.native_task.nunique()==1
            tags=dict(person=p,visit=v,task=task,block=part+1,dataset='Forenzo')
            info=dict(**tags,native=t.native_task.iloc[0],kept=states[p,v,task]=='usable',
                      native_runs=' '.join(map(str,t.native_run)),file_runs=' '.join(map(str,t.run)))
            amplitudes=[];y=[];u=[];n=[]
            for row in t.itertuples():
                path=base/f'ferspec/P{p:02d}'/(Path(row.source).stem+'.npz')
                r=json.loads(path.with_suffix('.json').read_text())
                assert r['sha256']==row.sha256 and r['derived']==digest(path)
                with np.load(path) as q:
                    assert int(q['first'])==1-STEP and str(q['task'])==task
                    assert int(q['native_run'])==row.native_run and str(q['native_task'])==row.native_task
                    powers=np.sqrt(q['power'])
                    amplitudes.append(np.pad(powers,((0,0),(0,LAST+STEP-powers.shape[1]),(0,0)),constant_values=np.nan))
                    y.append(q['command']);u.append(q['edge']);n.append(q['duration']//40)
                    used.append(row.source)
            yield info,(tags,np.concatenate(amplitudes),np.concatenate(y),np.concatenate(u),np.concatenate(n),len(y[0]))
    assert len(used)==len(set(used))==1125

def assess(data,options):
    cal=data.subset(data.run==2);test=data.subset(data.run==3)
    a=cal.design('own');b=test.design('own')
    # Only calibration costs choose a prediction. Test costs are kept for a separate check.
    def costs(d):return {name:score(d,w) for name,(w,t) in options.items()}
    train=costs(a);held=costs(b)
    prediction={name:edges(project(b,w)@r) for name,(w,r) in options.items()}
    best=sorted(train,key=train.get);rep=sorted(held,key=held.get)
    return dict(cal=best[0],cal_second=best[1],test=rep[0],test_second=rep[1],
                cal_gap=train[best[1]]-train[best[0]],test_gap=held[rep[1]]-held[rep[0]]),train,held,prediction

def run(base,dest):
    dest.mkdir(exist_ok=True,parents=True)
    library={i:profiles('primary' if i==0 else 'reverse') for i in (0,1)}
    arms=sorted(library[0])
    reference={name:(np.array(MAPS['sum' if name=='MIOSA' else name]),np.eye(2)) for name in arms}
    results=[];all_scores=[]
    for i,(info,item) in enumerate(by_native(base,ROOT/'results/S27/source.csv')):
        _,s=process((i,item));u=s.actual[-25:];cmd=s.cmd[-25:]
        a,b,c,d=assess(s,library[info['person']%2])
        alt,_,_,_=assess(s,reference)
        valid=u>0;mistake=valid&(cmd!=u)
        output=dict(**info,**a,canonical_cal=alt['cal'],canonical_test=alt['test'],events=len(u),
                 reached=sum(valid),errors=sum(mistake),early_cal=sum(s.n[:25]<151),early_test=sum(s.n[25:]<151))
        for name in arms:
            output['cost_'+name]=b[name]
            output['correct_'+name]=sum((d[name]==u)&valid)
            all_scores.append(dict(**info,candidate=name,cost_cal=b[name],cost_test=c[name],reached=sum(valid),
                    matched=sum((d[name]==u)&valid),mistakes=sum(mistake),on_mistakes=sum((d[name]==u)&mistake)))
        results.append(output)
    records=pd.DataFrame(results)
    assert len(records)==375 and records.kept.sum()==369
    assert records.reached.sum()+sum((r['events']-r['reached']) for r in results)==375*25
    records['required']=''
    for _,g in records.groupby(['person','visit']):
        assert len(g)==5
        a,t=linear_sum_assignment(g[['cost_'+k for k in arms]].to_numpy())
        records.loc[g.index[a],'required']=np.array(arms)[t]
    summary=[]
    for key,g in [('retained',records[records.kept]),('withheld',records[~records.kept])]:
        for label in ['cal','test','canonical_cal','required','task','native']:
            selected=[getattr(r,'correct_'+getattr(r,label)) for r in g.itertuples()]
            summary.append(dict(support=key,selection=label,blocks=len(g),filename_compatible=sum(g[label]==g.task),
                    embedded_compatible=sum(g[label]==g.native),repeat_test=sum(g[label]==g.test),
                    reached=g.reached.sum(),pooled_matched=sum(selected),pooled_accuracy=100*sum(selected)/g.reached.sum()))
    for odd,count in ((0,174),(1,187)):
        q=records[records.kept&(records.person%2==odd)]
        assert sum(q.cal==q.task)==count
    records.to_csv(dest/'blocks.csv',index=False)
    pd.DataFrame(all_scores).to_csv(dest/'alternative_scores.csv',index=False)
    pd.DataFrame(summary).to_csv(dest/'summary.csv',index=False)
    show=['person','visit','task','native','native_runs','cal','test','required','canonical_cal','reached',*['correct_'+k for k in arms]]
    print(records[~records.kept][show].to_string(index=False))
    print(pd.DataFrame(summary).round(3).to_string(index=False))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
