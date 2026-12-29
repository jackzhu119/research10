"""S630. Shift-only exchange with earlier and proximal baselines.
No hand truth available to forecast generation. Same masks on both days.
"""
import json,numpy as np,pandas as pd
from moment_apply import OUT,BASE,ROOT,locked,tab,digest,VIEWS,CHECK,subset,measured,FULL,MOTOR,heads,MASKS,names
from bipolar_seal import models
from bipolar_centroid import covariances
from day_inputs import VAULT
from rest_mdm import score
from rest_ready import load_head
from rotation_decomposition import save

TARGET=BASE/'s630carry'/'sealed.npz'
GROUP=['mdm14','mdm7','mdm6','moments6']
SELECT=[j for j,m in enumerate(MASKS)if len(m)==6]


def keys():
    roster=dict(locked())
    base=roster['Lee1_test']
    assert len(base)==53 and roster['Lee2_test']==[k.replace('-1-test','-2-test')for k in base]
    return [base,roster['Lee2_test']]


def summarize(quiet):
    banks=models()[1]
    offsets={h:[]for h in GROUP}
    for n,X in [(14,quiet),(7,measured(quiet,subset(FULL,MOTOR)))]:
        s=load_head(n).raw(X)
        offsets['mdm'+str(n)]=[s.sum(1).mean()/52.]
    for j in SELECT:
        keep=MASKS[j]
        a=measured(quiet,subset(FULL,names(keep)))
        key=''.join(map(str,keep))
        m=score(a,banks[key+'_inverse'],banks[key+'_scale'])
        offsets['mdm6'].append(m.sum(1).mean()/52.)
        offsets['moments6'].append(heads()[j].raw(covariances(a)).sum(1).mean()/52.)
    return offsets


def run():
    ref=VAULT/'offsets.npz'
    assert digest(ref)==pd.read_csv(ROOT/'results/S590/seal.csv').sha.item()
    with np.load(ref)as z:prior={k:v for k,v in z.items()if 'update'not in k}
    x={}
    for day,items in enumerate(keys(),1):
        for phase in ['early','proximal']:
            rows=[]
            for i,key in enumerate(items):
                k=key.replace('test','train')if phase=='early'else key
                f=VIEWS/'inputs'/(k+'.npz')
                meta=json.loads((CHECK/(k+'.json')).read_text())
                assert digest(f)==meta['inputs']and meta['first']>meta['pre_end']
                with np.load(f)as z:row=summarize(z['rest'])
                np.testing.assert_allclose([row['mdm14'][0],row['mdm7'][0]],
                        prior[phase+str(day)][i].mean(1),atol=1.e-9,rtol=0)
                if phase=='proximal':
                    with np.load(OUT/'base'/(key+'.npz'))as z:
                        np.testing.assert_allclose(row['mdm6'],z['shift'][2,SELECT],atol=1e-9)
                        np.testing.assert_allclose(row['moments6'],z['shift'][0,SELECT],atol=1e-9)
                rows.append(row)
            for h in GROUP:x[f'{phase}_{day}_{h}']=np.stack([q[h]for q in rows])
            print(day,phase,len(rows),flush=True)
    save(TARGET,**x)
    tab(630,'seal',[dict(people=53,days=2,rests=212,sha=digest(TARGET),heads=len(GROUP),masks=7)])


def checked():
    assert pd.read_csv(ROOT/'results/S630/seal.csv').sha.item()==digest(TARGET)
    with np.load(TARGET)as a:return dict(a)


if __name__=='__main__':run()
