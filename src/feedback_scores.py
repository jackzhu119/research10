"""S522. Separate wave scores without any next-panel membership inputs."""
import numpy as np
import pandas as pd
from first_order import BASE,tab
from fit_forecasts import CHECK,OUT as PRE,load,project
from rotation_decomposition import save
from prompt_calibration import calibrate
from typing_packets import digest

OUT=BASE/'s522out'
BY=['person','mode','session','nchan']


def cut(f):
    t=load('clock',f)
    g=t['group']
    return (int(g[-1])+1)//2 if len(g)else 0


def paired():
    ref=pd.read_csv(CHECK/'files.csv')
    return ref.merge(ref.loc[ref.phase=='copy',BY].drop_duplicates(),how='inner',on=BY,validate='many_to_one')


def generate():
    stats=[]
    d=paired()
    assert len(d[d.phase=='copy'])==283
    for tag,grp in d.groupby(BY):
        a=grp[grp.phase=='cal']
        b=grp[grp.phase=='copy']
        X=[];Y=[];names=set()
        for f in a.file:
            g=load('clock',f)
            yes=g['group']<cut(f)
            assert g['valid'].all()and len(np.unique(g['group'][yes]))==cut(f)
            v,c=project(load('wave',f),'same')
            names.add(c)
            X.append(v[yes]);Y.append(load('answers',f)['target'][yes])
        w,err=calibrate(np.concatenate(X),np.concatenate(Y))
        with np.load(PRE/'pred'/f'{b.file.min():03d}.npz')as q:past=q['past_weights']
        for row in grp.itertuples():
            f=row.file
            raw=load('wave',f)
            z,c=project(raw,'same')
            names.add(c);assert len(names)==1
            four,_=project(raw,'past')
            z0=four@past
            if row.phase=='copy':
                with np.load(PRE/'pred'/f'{f:03d}.npz')as q:
                    np.testing.assert_array_equal(past,q['past_weights'])
                    np.testing.assert_array_equal(z0,q['past'])
            save(OUT/'scores'/f'{f:03d}.npz',past=z0,head=z@w,past_w=past,head_w=w,
                 first_test=np.array(cut(f) if row.phase=='cal'else 0))
        stats.append(dict(**dict(zip(BY,tag)),files=len(grp),cal_files=len(a),nhead=sum(map(len,X)),error=err))
    df=pd.DataFrame(stats)
    df.to_csv(OUT/'fits.csv',index=False)
    case=digest(list((OUT/'scores').glob('*.npz')))
    assert case['files']==len(d)
    tab(522,'seal',[case])
    tab(522,'fits',df.groupby('mode').agg(people=('person','nunique'),visits=('nhead','size'),
         files=('files','sum'),cal_files=('cal_files','sum'),min_samples=('nhead','min'),
         max_samples=('nhead','max'),max_error=('error','max')).reset_index())
    print(case)


if __name__=='__main__':generate()
