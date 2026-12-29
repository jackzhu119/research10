"""S592. Extract the predeclared LR opportunity support, without side labels.

The population involves four tasks. This uses original task markers to
identify the eligible timing, thus it cannot be called online four-way
decoding. Side identities are not provided to the replay engine.
"""
from replay_engine import AUDIT,BASE,tab,digest,save,verified,CHECK,loadmat,sha256,json,np


def times():
    source=[]
    for _,keys in verified('graz'):
        for k in keys:
            _,person,v=k.split('-')
            f=BASE/'external'/('A'+person+('T'if v=='1'else 'E')+'.mat')
            meta=json.loads((CHECK/(k+'.json')).read_text())
            assert digest(f)==meta['legacy_sha']
            g=loadmat(f,simplify_cells=True)['data'][-6:]
            ids=np.stack([t['trial'][t['y']<=2].astype(int)-1+500 for t in g])
            assert ids.shape==(6,24)
            z=AUDIT/'ticks'/(k+'.npz')
            save(z,ids=ids)
            source.append(digest(z))
    assert len(source)==17
    seal=sha256(''.join(source).encode()).hexdigest()
    tab(592,'ticks',[dict(sessions=len(source),n=144*len(source),seal=seal)])


if __name__=='__main__':times()
