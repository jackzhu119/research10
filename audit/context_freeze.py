"""S779-780. Freeze distance contributions separately for every role."""
from context_baseline import (BASE,ROOT,np,pd,verify,stamp_files,seal as old,tab,save,
            file,plans,fold,score,answers,all_panels,physical,digest)
from context_factor import fit,contributions,measured,shuffled_now
from evidence_rotation import split_max
from scipy.spatial.distance import cdist

OUT=BASE/'s779frozen'
READ=BASE/'s779read'


def name(z):return OUT/file(z).name


def seal():return digest(list(OUT.glob('*.npz')))


def confirm():
    verify()
    for f,s in [(stamp_files,774),(old,775)]:
        assert f()==pd.read_csv(ROOT/f'results/S{s}/seal.csv').iloc[0].to_dict()


def prepare():
    confirm()
    rows=[]
    for g,zz in all_panels().items():
        x={z:score(z)for z in zz}
        for f in (0,1):
            donors=[z for z in zz if fold(z)!=f];test=[z for z in zz if fold(z)==f]
            assert not {z[1]for z in donors}&{z[1]for z in test}
            model=fit([(x[z],answers(z)[3:])for z in donors])
            active,b=model
            sizes=[]
            for z in test:
                s=contributions(model,x[z])
                r=measured(s)
                with np.load(plans(z))as a:
                    np.testing.assert_array_equal(active,np.flatnonzero(a['freq']))
                    np.testing.assert_allclose(b[:3].transpose(1,0,2),a['bank'],rtol=0,atol=5.e-14)
                    np.testing.assert_array_equal(r[1],a['prob'][a['names'].tolist().index('centroid')][:,active])
                # Direct current+past distance audit, including repeated augmented centers.
                from context_factor import arrays
                h,w,_=arrays(x[z]);d=np.concatenate([h,w[:,None]],1).reshape(len(w),-1)
                for m,j in [([0,1,2,3],2),([4,4,4,3],3)]:
                    q=b[m].transpose(1,0,2).reshape(len(active),-1)
                    np.testing.assert_array_equal(split_max(-cdist(d,q,'sqeuclidean')),r[j])
                save(name(z),active=active,bank=b,component=s,held=f,
                      recorded=r,sham=shuffled_now(s))
                sizes.append(len(w))
            rows.append(dict(panel=g,fold=f,bank=len(active),width=b.shape[2],
                        runs=len(test),queries=sum(sizes),min_commands=min(sizes)+3,
                        max_commands=max(sizes)+3,assignments=sum(q*q*(q+1)*(q+2)for q in sizes)))
    assert sum(p['queries']for p in rows)==10838
    tab(779,'plan',rows);tab(779,'seal',[seal()])
    print(seal(),sum(p['assignments']for p in rows))


if __name__=='__main__':prepare()
