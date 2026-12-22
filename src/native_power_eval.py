"""S245. Matched energy and spatial controls in a common forecasting comparison."""
from pathlib import Path
import sys
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from thapa_audit import trials
from thapa_native import ROOT
from thapa_history import corrected,streamed,SIGNS
from choice_projection import normalize,separate,EXTRA,SPECS
from choice_bets import ranks
from sensor_increment import history,prepare,design
from choice_logit import fit,logp,tie_score
from native_power import ORDER,TERMS,SECONDARY,PE,POWER

RULES=['JK','matched']+TERMS+SECONDARY
def columns(h,qa,extra,power):
    d={'H':h,'Q':ranks(qa[:,0])[...,None],'A':ranks(qa[:,1])[...,None],
       'D':normalize(qa[:,0])[...,None],'B':normalize(qa[:,1])[...,None]}
    for code in EXTRA:d[code]=ranks(extra[:,EXTRA.index(code)])[...,None]
    q=design(d,SPECS['JK'])
    add=ranks(power).transpose(0,2,1)
    richer=np.concatenate([q,add[:,:,[POWER.index(k)for k in PE]]],axis=-1)
    yield q;yield richer
    for kind in RULES[2:]:yield np.concatenate([richer,add[:,:,POWER.index(kind),None]],axis=-1)

def run(setting):
    j,k=setting
    pred=np.full((len(u),len(RULES),4),np.nan)
    row=[]
    parts=list(prepare(u,None))
    for l,v in enumerate(columns(h,qa[:,:,j],extra[:,:,j],power[k,:,j])):
        for pid,tr,te in parts:
            w,gap=fit(v[tr],u.y.values[tr])
            pred[te,l]=logp(v[te],w)
            row.append(dict(method=RULES[l],person=pid,bound=gap,weight=w[-1]))
    held=u.day>1
    return pred[held],pd.DataFrame(row)

def summary(v,pred):
    y=v.y.values
    np.testing.assert_allclose(np.exp(pred).sum(-1),1.,atol=1e-12)
    score=np.take_along_axis(pred,y[:,None,None],axis=-1)[...,0]
    hit=tie_score(pred,y[:,None])
    side,within=separate(pred[:,None],y,SIGNS[:,0])
    for pid,a in v.reset_index(drop=True).groupby('person'):
        for j,name in enumerate(RULES):
            ix=a.index
            yield dict(person=pid,n=len(a),fs=a.fs.iloc[0],method=name,nats=score[ix,j].mean(),
                     accuracy=hit[ix,j].mean(),side=side[ix,0,j].mean(),given_side=within[ix,0,j].mean())

def tests(v):
    p=v.pivot(index='person',columns='method',values='nats')
    q={k:p[k]-p.matched for k in TERMS}
    q['local_beta_minus_local']=p.local_beta-p.local
    return corrected(q)

def main(base):
    global u,h,qa,extra,power
    pri=base/'s245';out=ROOT/'results/S245'
    u=streamed(trials(base))[0].reset_index(names='native')
    h=history(u);held=u[u.day>1]
    with np.load(pri/'classifiers.npz')as f:
        np.testing.assert_equal(f['index'],u.native.values)
        np.testing.assert_equal(f['windows'],ORDER);np.testing.assert_equal(f['names'],POWER)
        qa,extra,power=[f[key]for key in ['sensors','extra','power']]
    with np.load(base/'s242/forecasts.npz')as f:
        orig=f['logq'][0,:,:,f['methods'].tolist().index('JK')]
        np.testing.assert_equal(f['index'],held.native.values)
    choices=[(j,0)for j in range(len(ORDER))]+[(2,1)]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork'))as pool:parts=list(pool.map(run,choices))
    frames=[];calib=[];z={}
    for (j,k),(logq,f) in zip(choices,parts):
        name=ORDER[j] if not k else 'taper'
        z[name]=logq
        if j in [0,2,3]:np.testing.assert_allclose(logq[:,0],orig[:,j],atol=1e-9,rtol=1e-11)
        frames.append(pd.DataFrame(summary(held,logq)).assign(window=name))
        calib.append(f.assign(window=name))
    np.savez_compressed(pri/'logq.npz',index=held.native,methods=RULES,**z)
    a=pd.concat(frames,ignore_index=True);b=pd.concat(calib,ignore_index=True)
    a.to_csv(pri/'people.csv',index=False);b.to_csv(pri/'fits.csv',index=False)
    b.groupby(['window','method']).agg(rows=('bound','size'),max_error=('bound','max'),mean_final_weight=('weight','mean')).to_csv(out/'fits.csv')
    w=a.groupby(['window','method']).agg(people=('person','size'),trials=('n','sum'),nats=('nats','mean'),
          accuracy=('accuracy','mean'),side=('side','mean'),given_side=('given_side','mean'))
    w.to_csv(out/'summary.csv')
    pre=a[a.window=='pre']
    primary=tests(pre)
    primary.to_csv(out/'tests.csv',index=False)
    sens=pd.concat([tests(g).assign(window=name) for name,g in a.groupby('window') if name!='pre']+
        [tests(pre[pre.fs==250]).assign(window='fs250')])
    sens.to_csv(out/'sensitivity.csv',index=False)
    print(w.loc['pre'].round(5).to_string());print(primary[['test','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(6).to_string(index=False))
    print(sens.pivot(index='test',columns='window',values='estimate').round(5).to_string())
if __name__=='__main__':main(Path(sys.argv[1]))
