"""Local examples using only synthetic observations and public display geometry.
Run python Examples.py to exercise all documented research checks.
Use --export NEW_DIRECTORY to write small inputs for the command line tools.
"""
from pathlib import Path
import argparse,json,sys
import numpy as np

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'Tools'))
from mi_replay import SEVEN,Replay,Head,rest,epochs
from surviving_trial import Trial
from rest_state import State,Model
from quiet_forecast import forecast
from quota_check import bounds
from display_audit import screen
from design_pairs import report
from pair_utility import compare
from command_support import report as support
from counter_schedule import plan,evaluate
from position_plan import assign,check_plan
from role_exposure import solve
from partition_repair import edits


def run(folder=None):
    if folder is not None:
        folder=Path(folder)
        folder.mkdir(exist_ok=False)
    def export(name,data):
        if folder is not None:np.savez_compressed(folder/(name+'.npz'),**data)
    gen=np.random.default_rng(643)
    # Education only: target keys, folds and clocks below are synthetic.
    layouts=[]
    for f in sorted((BASE/'Layouts').glob('*.npz')):
        with np.load(f,allow_pickle=False)as z:layouts.append((z['source'],z['edits']))
    assert len(layouts)==40
    assert sum(edits(u,v)[0]for u,v in layouts)==122
    assert sum(len(np.unique(u.T,axis=0))<36 for u,_ in layouts)==38
    n=10;m=18
    design=np.stack([v for u,v in layouts[:n]])
    t=np.arange(n)[:,None]*5000+np.arange(m)*200
    split=gen.permutation(n*m)%5
    sample=dict(design=design.reshape(-1,36),command=np.repeat(np.arange(n),m),
                onset=t.ravel(),fold=split)
    export('Split',sample)
    check,safe=screen(sample,600)
    assert check['existing']['exposed_rows']>0
    assert check['proposed']['auc_optimal']==.5 and check['proposed']['exposed_rows']==0
    assert check['proposed']['forced_mean']==0 and safe.shape==split.shape
    hits=pred=0
    for a,f,y in zip(design,split.reshape(n,m),gen.integers(0,36,n)):
        for k in range(5):
            obs=f!=k
            q,_=solve(a,obs,a[obs,y])
            ok=(q>=0)&~obs
            hits+=int((q[ok]==a[ok,y]).sum());pred+=int(ok.sum())
    assert hits==pred and pred>0
    # Unequal flash sizes. Cycle all keys to evaluate the specified uniform null.
    x=np.array([[1,0,0,0,0,0],[0,1,0,0,0,0],[0,0,1,0,0,0],
                [0,0,0,1,0,0],[0,0,0,0,1,0],[0,0,0,0,0,1],
                [1,1,1,0,0,0],[0,0,0,1,1,1],[1,0,1,0,1,0],[0,1,0,1,0,1]])
    y=np.arange(6)
    variable=dict(design=np.stack([x]*6),scores=np.stack([x.sum(1)[None,:]]*6),answers=y)
    export('Size',variable)
    sizes=report(**variable)
    assert sizes['original']['auc'][0]>.5
    assert abs(sizes['balanced']['auc'][0]-.5)<1.e-12
    assert sizes['same_size']['auc'][0]==.5

    # Synthetic pairs with a gain in successes and in total reversals.
    actions=dict(truth=[0,1,0,1],continuous=[1,0,1],baseline=[0]*4,current=[0,1,1,0])
    export('Pairs',actions)
    change=compare(**actions)['parts']['opposite']['change']
    assert change['both']==change['wrong']==.5 and change['signed']==0.

    items=np.tile([0,1,0,2,3,1,2,3],(8,1))
    export('Cues',dict(items=items))
    planned=plan(items,649)
    assert evaluate(items,planned)['balanced']['information']==0.
    options=np.array([[0,0],[3,3],[0,3],[0,3],[4,2],[4,4],[4,3],[1,0],[1,2]])
    export('Options',dict(items=options))
    verify=check_plan(options,assign(options,651))
    assert verify['balanced_hits']==6 and verify['global_hits']==5
    ballot=np.eye(4)[items.ravel()]
    trial=dict(person=np.repeat(np.arange(8),8),phase=np.zeros(64,'i'),
               position=np.tile(np.arange(8),8),target=planned.ravel(),ballot=ballot,
               design=np.tile(np.eye(4),(64,1,1)))
    export('Choice',trial)
    check_keys=support(**trial)['position']['means']
    assert check_keys['ballot_excess']==0. and check_keys['support']>0.

    counts=dict(left=50,right=50,counts=[[33,0],[11,56]])
    ranges=bounds(**counts)
    assert ranges['absolute_gap_reduction']['low']==.22 and ranges['ba_change']['sign']=='undetermined'
    if folder is not None:(folder/'Totals.json').write_text(json.dumps(counts),encoding='utf-8')

    # Unlabeled 21 seconds and independent trials. No session labels are used.
    h=Head.load(BASE/'Models/model7.npz')
    fs=1000
    r=gen.normal(size=(7,21*fs))
    state=Replay.prepare(h,rest(r,SEVEN,fs),rest_ready=True)
    export('Rest',dict(names=SEVEN,fs=fs,rest=r))
    bank=Model(BASE/'Models/model6.npz')
    full=State.calibrate(Model(BASE/'Models/model7.npz'),r,SEVEN,fs)
    assert full.values.size==29
    eeg=gen.normal(size=(7,3*fs))
    t=2463
    result=[]
    for j,name in enumerate(SEVEN):
        keep=[v for v in SEVEN if v!=name]
        smaller=np.delete(eeg,j,axis=0)
        q=Trial(fs)
        q.push(eeg[:,:t],SEVEN,0)
        q.lose(name)
        q.push(smaller[:,t:],keep,t)
        c=epochs(smaller[None],keep,fs,keep)
        a=state.activate(name).predict(c)[0]
        b=q.predict(state)
        result.append(abs(float(a)-b))
        assert abs(full.predict(q.covariance()[None],name)[0]-a)<1.e-10
        quiet=np.delete(r,j,axis=0)
        direct=State.calibrate(bank,quiet,keep,fs,name)
        assert direct.values.size==1 and np.isfinite(direct.waveform(smaller[None],keep,fs,name)).all()
        assert forecast(direct)['site']==name
        if name=='C3':
            export('Rest6',dict(names=keep,fs=fs,rest=quiet))
            export('Fault',dict(names=keep,fs=fs,epochs=smaller[None]))
    assert max(result)<1.e-10
    return dict(scope='Synthetic examples only. No participant data or clinical use.',
        layouts=len(layouts),retained_rows=len(safe),expected_before=check['existing']['forced_mean'],
        expected_after=check['proposed']['forced_mean'],verified_role_bits=pred,
        size_only={k:v['auc'][0]for k,v in sizes.items()},single_loss_sites=len(result),
        double_success_gain=change['both'],double_error_gain=change['wrong'],
        lost_at_tick=t,remaining_state_array_bytes=q.numeric_bytes,max_error=max(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export',type=Path)
    print(json.dumps(run(p.parse_args().export),indent=2,allow_nan=False))
