"""Independent implementation of the same 30 fixed comparisons on all 9542
commands. Only use pipes in memory. No trial or participant data in bundle."""
import numpy as np,pandas as pd
import json,subprocess,hashlib
from gain_lock import ROOT,tab,panel,verify,ALL
from typing_packets import digest
JS=ROOT/'audit/impactkit/Command.js'
RUN="""let c=require('./audit/impactkit/Command.js');
let d=JSON.parse(require('fs').readFileSync(0,'utf8'));
let v=[false,true].map(r=>c.evaluate(d.csv,d.K,r));
process.stdout.write(JSON.stringify(v));"""
MAP=dict(reference='reference',n='test',commands='queries')
OTHERS=dict(coverage='covered',selected='reference',room='headroom',correct='no_remaining',help='positive_part',
            loss='negative_part')


def main():
    verify()
    base=pd.read_csv(ROOT/'results/S728/training.csv')
    test=pd.read_csv(ROOT/'results/S728/levels.csv')
    items=[]
    for g in ALL:
        data=panel(g,True)
        u,h,t,y,x=data[:5]
        rows=['person,phase,position,target,first,eeg']
        for i in range(len(u)):
            first=' '.join(map(str,np.flatnonzero(x[i])))
            eeg=''if g=='BS'else str(float(data[5][i]))
            rows.append(','.join(map(str,(u[i],h[i],t[i],y[i],first,eeg))))
        s=json.dumps(dict(csv='\n'.join(rows),K=x.shape[1]))
        j=json.loads(subprocess.check_output(['node','-e',RUN],input=s.encode(),cwd=ROOT))
        errors=[];other=0
        for arm,a in enumerate(j):
            r=base[(base.panel==g)&(base.reverse==arm)].iloc[0]
            z=test[(test.panel==g)&(test.reverse==arm)].iloc[0]
            assert r.policy==a.pop('rule')==z.rule
            other+=1
            errors.extend(abs(a.pop('train')-r[['uniform','first','phase','position']].to_numpy(float)))
            for k,v in a.items():
                if k in MAP:
                    assert int(r[MAP[k]])==v
                    other+=1
                    continue
                val=z[OTHERS.get(k,k)]
                if v is None:assert np.isnan(val);other+=1
                else:errors.append(abs(val-v))
        assert max(errors)<1.1e-11,(g,max(errors))
        items.append(dict(panel=g,commands=len(u),splits=2,discrete_checks=other,comparisons=len(errors),
                       max_error=max(errors)))
    tab(729,'implementation',items)
    tab(729,'code',[dict(sha256=hashlib.sha256(JS.read_bytes()).hexdigest())])
    d=pd.DataFrame(items)
    print(d[['commands','splits','discrete_checks','comparisons']].sum().to_dict(),d.max_error.max())


if __name__=='__main__':main()
