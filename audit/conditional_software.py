"""Independent JS and Python design and observation checks. Private inputs via pipe."""
import hashlib,json,subprocess
from collections import Counter
import pandas as pd,numpy as np
from longitudinal_design import original,entries,verify,partitions,tab,ROOT
from conditional_actual import extra
from fold_counterbalance import forecast,assess
from counter_schedule import hist,encode
SRC=ROOT/'audit/impactkit/Cue.js'
JS=r"""
const cue=require(process.argv[1]),fs=require('fs');
const jobs=JSON.parse(fs.readFileSync(0,'utf8'));
const rows=[];
for(const [d,t]of jobs){
 const observed=cue.parse(t);
 const z=cue.observed(observed);
 let failed=false;
 try{cue.generate(observed)}catch(e){failed=true}
 if(!failed)throw Error('Observed table can be replanned');
 if(d){
  const x=cue.parse(d),p=cue.forecast(x);
  const y=cue.generate(x);
  const table=cue.parse(y);
  rows.push([z,p,y,cue.observed(table)])
 }else rows.push([z])
}
process.stdout.write(JSON.stringify(rows));
"""


def encode_table(x,f,tag):
    return ','.join(['person','fold']+[tag+str(j)for j in range(x.shape[1])])+'\n'+''.join(
        ','.join(map(str,[j,int(g),*a]))+'\n'for j,(g,a)in enumerate(zip(f,x)))


def assemble():
    for h,x,b,f,_ in entries(original()[0]):
        _,z=encode(x)
        yield h,z,f,True
    for h,x in extra():
        _,z=encode(x)
        for f in partitions(len(z)):yield h,z,f,False


def check(t,f,x):
    h,*s=t.strip().splitlines()
    assert h=='person,fold,'+','.join('t'+str(j) for j in range(x.shape[1]))
    v=np.array([list(map(int,a.split(',')))for a in s])
    assert np.array_equal(v[:,0],np.arange(len(x)))and np.array_equal(v[:,1],f)
    y=v[:,2:]
    assert y.shape==x.shape and np.array_equal(np.sort(x),np.sort(y))
    for ix in np.unique(f):
        for item in np.unique(x):
            assert np.ptp((y[f==ix]==item).sum(0))<=1
    return y


def main():
    verify()
    u=list(assemble())
    payload=[(encode_table(hist(x),f,'q')if generate else None,encode_table(x,f,'t'))for _,x,f,generate in u]
    assert len(u)==84
    proc=subprocess.run(['node','-e',JS,str(SRC)],input=json.dumps(payload),text=True,
                        check=True,capture_output=True,timeout=120)
    values=json.loads(proc.stdout)
    assert len(values)==len(u)
    rows=[]
    for (meta,x,f,g),result in zip(u,values):
        err=[]
        def compare(alt,base,length):
            assert len(alt)==length
            for k,z in alt.items():
                assert np.isfinite(z)and abs(z-base[k])<1.e-10,k
                err.append(abs(z-base[k]))
        compare(result[0],assess(x,f),6)
        if g:
            compare(result[1],forecast(x,f),9)
            y=check(result[2],f,x)
            compare(result[3],assess(y,f),6)
        rows.append(dict(**meta,people=len(x),folds=len(set(f)),slots=x.shape[1],events=x.size,
                  read_only=1,generated=int(g),checks=len(err),max_error=max(err)))
    z=pd.DataFrame(rows)
    tab(736,'comparison',z)
    tab(736,'code',[dict(sha256=hashlib.sha256(SRC.read_bytes()).hexdigest(),generations=z.generated.sum(),
             readonly=z.read_only.sum(),checks=z.checks.sum(),largest=z.max_error.max())])
    print('Checked',len(rows),'inputs and',sum(z.generated),'generations. Max deviation',max(z.max_error))


if __name__=='__main__':main()
