"""S755. Compare unrestricted candidate decisions to recorded outputs and prompts."""
from collections import defaultdict
from scipy.stats import binomtest
from panel_clock import BASE,ROOT,tab,verify,frame,truth,np,pd,digest,name
from eye_first import OUT,seal,items,METHODS,review
from rest_compare import holm

SAVE=BASE/'s755read'
TEST='CBGazeNo'


def data():
    sealed=pd.read_csv(ROOT/'results/S755/seal.csv').iloc[0]
    assert seal()=={k:sealed[k]for k in ['files','size','sha256']}
    verify('H')
    inputs=[];donor=defaultdict(dict)
    for i,d in items():
        seen=defaultdict(int)
        for a in d['Test']:
            c=a['condition'];file=seen[c];seen[c]+=1
            x=frame(a);target,_=truth(a)
            assert x.valid.all() and x.coordinate_known.all()and not x.coordinate_mismatch.any()
            assert (x.output_unique-1==x.code).all() and (x.exposures>=7).all()
            with np.load(name(a,OUT))as z:
                q=z['predicted'];missing=z['missing']
                np.testing.assert_array_equal(review(z['scores']),q)
                assert z['methods'].tolist()==METHODS
            assert q.shape==(len(METHODS),len(target),72)
            for j,t in enumerate(target):
                donor[c,file,j][i]=int(t)
                row=x.iloc[j];o=row.code
                label=dict(condition=c,person=i,file=file,char=j,first=int(j==0),
                           missing=int(missing[j]),flashes=row.exposures,logged=int(o==t))
                inputs.append((label,int(t),q[:,j,t],q[:,j,o]))
    out=[]
    for r,actual,credit,agree in inputs:
        key=(r['condition'],r['file'],r['char'])
        other=[v for k,v in donor[key].items()if k!=r['person']]
        base=review(np.bincount(other,minlength=72)[None,:])[0,actual]
        z={k:v for k,v in zip(METHODS,credit)}
        out.append(dict(**r,**z,template=base,peers=len(other),
                        **{k+'_match':v for k,v in zip(METHODS,agree)}))
    a=pd.DataFrame(out)
    assert len(a)==1926 and a['first'].sum()==321 and a.missing.sum()==14
    assert not a.duplicated(['person','condition','file','char']).any()
    return a


def compare(v):
    w,l=int((v>1.e-12).sum()),int((v< -1.e-12).sum())
    bs=np.random.default_rng(755).choice(v,(20000,len(v))).mean(1)
    return dict(n=len(v),gain=v.mean(),lo=np.quantile(bs,.025),hi=np.quantile(bs,.975),
           better=w,worse=l,ties=len(v)-w-l,p=binomtest(w,w+l).pvalue if w+l else 1.)


def main():
    d=data()
    SAVE.mkdir(exist_ok=True)
    d.to_csv(SAVE/'levels.csv',index=False)
    summary=[];changes=[];tests=[];files=[]
    for c,t in d.groupby('condition'):
        assert t.person.nunique()==16
        files.append(dict(condition=c,n=t.person.nunique(),files=t['first'].sum(),
            missing=t.missing.sum(),no_peer=t.peers.eq(0).sum(),commands=len(t),
            issued_right=t.logged.sum(),flashes=t.flashes.sum()))
        for tag,block in [('all',t),('first',t[t['first']==1]),('later',t[t['first']==0])]:
            p=block.groupby('person',as_index=True).mean(numeric_only=True)
            assert len(p)==16
            for h in [*METHODS,'template','logged']:
                add=(block[h]*(1-block.logged)).sum()
                lost=((1-block[h])*block.logged).sum()
                np.testing.assert_allclose(add-lost,block[h].sum()-block.logged.sum(),atol=1.e-11)
                summary.append(dict(condition=c,part=tag,method=h,n=len(p),
                        commands=len(block),credited=block[h].sum(),accuracy=p[h].mean(),
                        added=add,spoiled=lost,output_agreement=p.get(h+'_match',pd.Series([np.nan])).mean()))
            for x,y in [('gaze','previous'),('joint','eeg'),('joint','gaze'),
                        ('gaze','early'),('gaze','template'),('jthree','gaze')]:
                s=dict(condition=c,part=tag,method=x,control=y,commands=len(block),
                      left=p[x].mean(),right=p[y].mean(),**compare(p[x]-p[y]))
                if c==TEST and ((tag=='later'and y=='previous')or(tag=='all'and x=='joint')):
                    tests.append(s.copy())
                s.pop('p');changes.append(s)
    assert len(tests)==3
    for r,v in zip(tests,holm([t['p']for t in tests])):r['holm']=v
    for k,records in [('primary',tests),('scores',summary),('coverage',files),('differences',changes),
                       ('readout',[digest([SAVE/'levels.csv'])])]:tab(755,k,records)
    print(pd.DataFrame(tests).round(7).to_string(index=False))
    a=pd.DataFrame(summary)
    print(a.query('part=="all"').pivot(index='condition',columns='method',values='accuracy').round(5).to_string())
    print(a.query("method=='gaze'")[['condition','part','commands','credited','accuracy','added','spoiled']].round(4).to_string(index=False))


if __name__=='__main__':main()
