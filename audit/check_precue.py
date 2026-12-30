"""S669. Pre-cue rail flag. No class labels needed."""
from concurrent.futures import ProcessPoolExecutor
import sys,numpy as np,pandas as pd
from known_flat import (BASE,ROOT,AR,SRC,RAW,TS,SITES,sha,table,header,json,
                         signed,limits,decode,save,tab,filekey,digest)
from pre_cue import rail_status,status_table
ALERT=BASE/'s669precue'


def blocks(k,part):
    meta=json.loads((TS/'meta'/(k+'.json')).read_text())
    f=RAW/(k+'.npz')
    assert sha(f)==meta['digital']
    with np.load(f)as z:
        assert z['relative'].tolist()==[-2000,2500]
        h=z['header'].tobytes()
        n,cols,scale,zero=header(h)
        assert z['sites'].tolist()==SITES
        lo,hi=limits(h)
        q=z['rest'][:1] if part=='quiet'else z['data'][:,:,slice(0,2000)if part=='before'else slice(2500,4500)]
    x=signed(q)
    np.testing.assert_array_equal(x,decode(q))
    assert x.shape[2]==(21000 if part=='quiet'else 2000)
    return rail_status(x,lo[cols],hi[cols])


def alert(r):
    k=filekey(r)
    a=blocks(k,'before')
    b=blocks(k,'quiet')
    save(ALERT/(k+'.npz'),pre=a,rest=b)


def assess(r):
    k=filekey(r)
    with np.load(ALERT/(k+'.npz'))as f:p=f['pre'];b=f['rest']
    t=blocks(k,'after')
    if k.startswith('C2'):
        with np.load(AR/(k+'.npz'))as z:
            np.testing.assert_array_equal(t!=0,z['rail'])
            np.testing.assert_array_equal(t!=0,z['constant'])
            np.testing.assert_array_equal(t,z['rail']*np.sign(z['codes']))
    row=dict(panel=r['panel'],owner=r['i'],group='pilot'if r['i']==1 else 'held',
            rest_flag=int(np.any(b)),**status_table(p,t))
    return row


def run(mode):
    tasks=table();tasks=tasks[tasks.kind=='data'].to_dict('records')
    assert len(tasks)==186
    files=[ALERT/(filekey(r)+'.npz')for r in tasks]
    if mode=='alert':
        with ProcessPoolExecutor(3)as ex:list(ex.map(alert,tasks))
        tab(669,'seal',[digest(files)])
    elif mode=='verify':
        assert digest(files)==pd.read_csv(ROOT/'results/S669/seal.csv').iloc[0].to_dict()
        assert digest(list(AR.glob('*.npz')))==pd.read_csv(ROOT/'results/S667/seal.csv').iloc[0].to_dict()
        with ProcessPoolExecutor(3)as ex:
            data=pd.DataFrame(ex.map(assess,tasks))
        out=[]
        for (panel,group),v in data.groupby(['panel','group']):
            out.append(dict(panel=panel,subset=group,people=v.owner.nunique(),
              people_positive=v[v.affected>0].owner.nunique(),people_alerted=v[v.sessions_flagged>0].owner.nunique(),
              **v.drop(columns=['panel','group','owner']).sum().to_dict()))
        tab(669,'detection',out)
    else:raise ValueError()


if __name__=='__main__':run(sys.argv[1])
