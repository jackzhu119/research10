"""S756. Frozen choice probabilities on every original file, including fixed duration."""
from eye_matched import np,pd,BASE,ROOT,tab,name,OUT,METHOD,seal,digest,items
from panel_clock import truth
from scipy.stats import binomtest
from rest_compare import holm

STORE=BASE/'s756measured'


def table():
    assert seal()==pd.read_csv(ROOT/'results/S756/seal.csv').to_dict('records')[0]
    for i,d in items():
        for phase in ('Train','Test'):
            for a in d[phase]:
                with np.load(name(a,OUT))as z:
                    assert z['methods'].tolist()==METHOD
                    q=z['probability'];l=z['length']
                y,_=truth(a)
                assert q.shape==(len(y),len(METHOD),72)
                u=q[np.arange(len(y)),:,y]
                for j,v in enumerate(u):
                    yield dict(person=i,phase=phase,condition=a['condition'],file=a['index'],
                               command=j,used=l[j],**dict(zip(METHOD,v)))


def main():
    df=pd.DataFrame(table())
    STORE.mkdir(exist_ok=True)
    df.to_csv(STORE/'cases.csv',index=False)
    tests=[];stats=[];detailed=[]
    for (phase,condition),r in df.groupby(['phase','condition']):
        p=r.groupby('person')[METHOD].mean()
        n=len(p)
        assert n==16
        ix=np.random.default_rng(756).integers(n,size=(20000,n))
        z=dict(phase=phase,condition=condition,n=n,commands=len(r))
        stats.append(dict(**z,support_min=r.used.min(),support_max=r.used.max(),**p.mean().to_dict()))
        for method,control in [('joint','joint_rotated'),('joint','gaze'),('joint','eeg'),
                               ('eeg','eeg_rotated'),('joint_average','gaze'),('joint_average','eeg_average'),
                               ('joint_three','gaze')]:
            q=(p[method]-p[control]).to_numpy()
            w=int((q>1.e-12).sum());l=int((q< -1.e-12).sum())
            delta=r[method]-r[control]
            value=q[ix].mean(1)
            t=dict(**z,method=method,control=control,score=p[method].mean(),reference=p[control].mean(),
                   gain=q.mean(),lo=np.quantile(value,.025),hi=np.quantile(value,.975),
                   wins=w,loss=l,ties=n-w-l,added=delta.clip(lower=0).sum(),
                   spoiled=-delta.clip(upper=0).sum())
            detailed.append(t)
            if (condition=='CBGazeNo'and control=='joint_rotated')or(phase=='Train'and method=='joint'):
                tests.append(dict(**t,p=binomtest(w,w+l).pvalue if w+l else 1.))
    assert len(tests)==4
    for r,p in zip(tests,holm([t['p']for t in tests])):r['holm']=p
    for k,data in [('primary',tests),('scores',stats),('differences',detailed),
                   ('readout',[digest([STORE/'cases.csv'])])]:tab(756,k,data)
    print(pd.DataFrame(tests).round(6).to_string(index=False))
    print(pd.DataFrame(stats).round(4).to_string(index=False))


if __name__=='__main__':main()
