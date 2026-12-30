"""S680. Sealed analytic projections for fixed margins, no fold draws here."""
import numpy as np
import pandas as pd
from first_order import ROOT,BASE,tab
from rotation_decomposition import save
from typing_packets import digest
import board_records as board
import board_predict as old
import benchmark_plan as benchmark
import transport_inputs as transport
from negative_likelihood import winner
from prior_readout import forecast,fold_sizes
from count_ledger import pairs,rate

PRE=BASE/'s680forecast'
NEW={'als':1,'matrix':2,'geo':2,'guger':3}
BNCI=[(g,i)for g in NEW for i in (range(1,9)if g=='als'else range(3,11)if g=='guger'else range(1,11))]
EARLIER=[('yagan',i)for i in benchmark.IDS]+transport.ALL
ALL=BNCI+EARLIER
STATS=['quota','known_fraction','raw','within','hard','updated','gain','ambiguous_increment']


def key(folder,g,i):return folder/f'{g}_{i:03d}.npz'


def earlier_check():
    benchmark.verify_pre()
    for g in transport.REC:transport.verify_input(g)
    transport.confirm(transport.PRE,'advance')


def board_check():
    for part,kind in [(board,'inputs'),(old,'seal')]:
        assert part.signature()==pd.read_csv(ROOT/f'results/S602/{kind}.csv').iloc[0].to_dict()
    a=pd.read_csv(board.VIEW/'files.csv')
    h=a[a.panel.isin(NEW)&(a.assessment>0)]
    assert len(h)==len(BNCI)and set(zip(h.panel,h.person))==set(BNCI)
    assert h.assessment.sum()==320 and (h.assessment*h.slots).sum()==37920
    return h


def design(g,i,h):
    a=h[(h.panel==g)&(h.person==i)]
    assert len(a)==1
    row=next(a.itertuples())
    ff=row.key+'.npz'
    t=row.calibration
    with np.load(board.LOW/ff)as z:
        tick=z['tick'][t:]
        code=z['code'][t:]
        table=z['table'][t:]
        hz=z['rate'].item()
        reg=z['regular'][t:].astype(float)
    with np.load(old.OUT/ff)as z:
        x=z['regular']
        np.testing.assert_allclose(x,reg@z['word_weight'],rtol=1e-9,atol=1e-9)
    assert tick.shape==code.shape==table.shape[:2]==x.shape==(row.assessment,row.slots)
    o=np.argsort(tick,axis=1)
    ix=np.arange(len(o))[:,None],o
    x=x[ix];table=table[ix];tick=tick[ix];code=code[ix]
    assert (np.diff(tick,axis=1)>0).all() and np.all(tick[1:,0]>tick[:-1,-1])
    assert table.shape[-1]==36 and np.isin(table,[0,1]).all()
    # All 36 hypotheses meet the design constraint before opening answer keys.
    assert (table.reshape(len(o),-1,12,36).sum(2)==2).all()
    assert (np.sort(code.reshape(-1,12),axis=-1)==np.arange(12)+code.min()).all()
    with np.load(board.TRUTH/ff)as z:target=z['y'].astype(int)
    assert target.shape==(len(o),) and np.isin(target,np.arange(36)).all()
    y=table[np.arange(len(target)),:,target].astype(int)
    vote=winner((x[:,None,:]@table)[:,0])
    assert np.isin(vote,[0,1]).all()
    right=vote[np.arange(len(o)),target]
    return dict(y=y.ravel(),x=x.ravel(),R=row.slots//12,command=row.assessment,hz=hz,run=row.run,
                target=target,correct=right,tick=tick,code=code)


def members(g,i,h=None):
    if g in NEW:
        r=design(g,i,h)
        return r['y'],r['x'],12,2,r['R'],r['command']
    if g=='yagan':
        _,_,_,y,x,_=benchmark.features(i)
        return y,x,13,2,15,len(y)//195
    _,y,x,_=transport.inputs(g,i)
    n,k,R,U=transport.CONFIG[g]
    return y.ravel(),x.ravel(),n,k,R,len(y)


def load_file(p):
    with np.load(p)as z:return {j:z[j].item()for j in z}


def checked():
    assert digest(list(PRE.glob('*.npz')))==pd.read_csv(ROOT/'results/S680/seal.csv').iloc[0].to_dict()


def compare_designs(h):
    a=[];paired=[]
    for g,i in BNCI:
        d=design(g,i,h)
        a.append(dict(panel=g,people=1,commands=d['command'],flashes=len(d['y']),
                      correct=d['correct'].sum(),eligible_cycles=len(d['y'])//12))
        if g!='matrix':continue
        b=design('geo',i,h)
        for m in ['target','code','y','hz','R','command']:
            np.testing.assert_array_equal(d[m],b[m])
        np.testing.assert_array_equal(np.diff(d['tick'],axis=1),np.diff(b['tick'],axis=1))
        assert not np.array_equal(d['x'],b['x'])
        good=d['correct'].astype(bool);other=b['correct'].astype(bool)
        paired.append(dict(people=1,same_targets=d['command'],same_slots=len(d['y']),
                           same_relative_ticks=d['tick'].size,different_absolute_ticks=(d['tick']!=b['tick']).sum(),
                           both=(good&other).sum(),matrix_only=(good&~other).sum(),
                           geo_only=(~good&other).sum(),neither=(~good&~other).sum()))
    v=pd.DataFrame(a).groupby('panel').sum()
    ref=pd.read_csv(ROOT/'results/S602/accuracy.csv').set_index('panel').loc[v.index]
    np.testing.assert_array_equal(v[['people','commands','correct']],ref[['people','commands','correct']])
    tab(680,'commands',v.assign(accuracy=v.correct/v.commands).reset_index())
    tab(680,'matched',[pd.DataFrame(paired).sum().to_dict()])


def main():
    h=board_check()
    earlier_check()
    compare_designs(h)
    a=[]
    for g,i in ALL:
        y,x,n,k,R,commands=members(g,i,h)
        r=forecast(y,x,int(n),int(k),5)
        assert len(y)==R*commands*n
        np.testing.assert_allclose(rate(pairs(y,x,np.zeros_like(y))),r['raw'],atol=1e-14,rtol=0)
        if g not in NEW:
            path=benchmark.PRE/f'p{i:02d}.npz' if g=='yagan'else transport.file(transport.PRE,g,i)
            b=load_file(path)
            for p,q in [('quota','session_auc'),('known_fraction','fraction_forced'),('raw','fixed')]:
                np.testing.assert_allclose(r[p],b[q],atol=1e-12,rtol=0)
            np.testing.assert_allclose(r['hard']-r['raw'],b['fixed_increment'],atol=1e-12,rtol=0)
        save(key(PRE,g,i),**r)
        fs=fold_sizes(r['cycles'],int(n),int(k),5)
        a.append(dict(panel=g,n=n,k=k,commands=commands,repeats=R,unequal=int(len(set(fs))>1),**r))
    t=pd.DataFrame(a);s=[]
    for g,v in t.groupby('panel'):
        s.append(dict(panel=g,role='application'if g in NEW else'earlier',people=len(v),
                      commands=v.commands.sum(),events=v.events.sum(),cycles=v.cycles.sum(),
                      unequal_sizes=v.unequal.sum(),**{m:v[m].mean()for m in STATS}))
    tab(680,'advance',s)
    tab(680,'seal',[digest(list(PRE.glob('*.npz')))])
    checked()
    print(pd.DataFrame(s).round(5).to_string(index=False))


if __name__=='__main__':main()
