"""S590. Precompute carry-forward and paired updates without day-two labels."""
import json
from hashlib import sha256
import numpy as np
from rest_compare import BASE,VIEWS,CHECK,OUT,digest,roster,read,tab
from rotation_decomposition import save

VAULT=BASE/'s590day'
HEADS=('full','intact')
PHASE={'early':'train','proximal':'test'}


def center(y,z):
    if set(y)!={0,1}:raise ValueError('Unidentifiable center')
    return .5*(z[:,y==0].mean(1)+z[:,y==1].mean(1))


def plan():
    rosters={tag:dict(roster(tag))for tag in ['1','2']}
    first=rosters['1']['Lee1_test']
    assert len(first)==53 and first[0]=='lee-02-1-test'
    clocks=[];distinct=set();sealed={}
    for v in (1,2):
        for key,phase in PHASE.items():
            keys=rosters[str(v)][f'Lee{v}_{phase}']
            assert keys==[name.replace('-1-',f'-{v}-').replace('test',phase)for name in first]
            b=[]
            for k in keys:
                a=json.loads((CHECK/(k+'.json')).read_text())
                raw=VIEWS/'inputs'/(k+'.npz')
                assert a['inputs']==digest(raw)and a['first']>=a['pre_end']+2000
                with np.load(raw)as f:
                    assert f['rest'].shape==(20,13,13)
                    stamp=sha256(f['rest'].tobytes()).hexdigest()
                    if stamp in distinct:raise ValueError('reused rest view')
                    distinct.add(stamp)
                clocks.append(a['first']-a['pre_end'])
                with np.load(OUT/(k+'.npz'))as f:
                    b.append([f[h+'_rest']for h in HEADS])
            sealed[key+str(v)]=np.array(b)
    # A historical task center can only be used for a returning person.
    carry=[]
    for k in first:
        y,d=read(k)
        carry.append([center(y,d[h])for h in HEADS])
    sealed['carry']=np.array(carry)
    for when in PHASE:
        sealed[when+'_update']=sealed['carry']+sealed[when+'2']-sealed[when+'1']
    assert all(w.shape==(53,2,5)and np.isfinite(w).all()for w in sealed.values())
    dest=VAULT/'offsets.npz'
    save(dest,**sealed)
    s=dict(people=len(first),segments=len(distinct),min_gap_ms=min(clocks),
           max_gap_ms=max(clocks),folds=5,sha=digest(dest))
    print(s)
    tab(590,'seal',[s])


if __name__=='__main__':plan()
