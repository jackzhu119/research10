"""S579. Release-time test with matched, exhaustive one-step counterfactual writes.

Measurements are never treated as neural ground truth. Generator state is used
only for producing different displays for the same recorded inputs. The reader
has an independent state and never receives a missing address.
"""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from first_update import Reader,Bank,Program
from direct_blocks import stieger
from shin_source import source
from shin_validation import jobs
from transfer_audit import extract
from rest_compare import assess,holm
from rest_sources import digest

DEST=BASE/'s579out'


def alternative(r,packet,feature,coordinate):
    # Reader.observe replaces its hypothesis map and appends one packet.
    # Preserve all past hypotheses and reuse immutable cached sufficient statistics.
    tmp=copy(r)
    tmp.bank=copy(r.bank)
    tmp.bank.chunks=r.bank.chunks.copy()
    tmp.bank.fact=r.bank.fact.copy()
    m,count=tmp.observe(packet,feature,coordinate)
    return m[-1],count


def vote(x):
    hit=(x==x.max(axis=-1,keepdims=True)).astype(float)
    return hit/hit.sum(axis=-1,keepdims=True)


def branch(generator,state,packet,feature):
    # Only output arrays of display coordinates. No state is given to the reader.
    d=generator.device
    j=generator.add(packet)
    worlds=[generator.update(state,k,j)for k in range(1,d.names+1)]
    raw,rendered=map(np.asarray,zip(*(generator.images(s,feature)for s in worlds)))
    return worlds,raw,rendered


def episode(program,packets,labels,pos):
    w=program.names
    r=Reader(program,{()},packets[:w],labels[:w])
    b=Bank(program)
    state=b.seed(())
    for packet,code in zip(packets[:w],labels[:w]):
        state=b.update(state,code,b.add(packet))
    for i in range(w,w+8):
        packet=packets[i]
        feature=packets[i+1][0]
        real=pos[i+1]
        real=np.where(abs(real-np.rint(real))>=1.e-6,real,np.rint(real))
        worlds,unrounded,positions=branch(b,state,packet,feature)
        distributions=[alternative(r,packet,feature,z)[0] for z in positions]
        # Pairing every candidate with the SAME position is a negative control.
        plain,count=r.observe(packet,feature,real)
        actual=plain[-1]
        common=np.repeat(actual[None,:],w,axis=0)
        before=vote(common).trace()/w
        late=vote(np.array(distributions)).trace()/w
        ideal=len(set(map(tuple,positions)))/w
        continuous=len(set(map(tuple,unrounded)))/w
        if not (abs(before-1/w)<1e-12 and late<=ideal+1e-12 and ideal<=continuous<=program.classes/w):
            raise AssertionError('Information bound')
        if w==4:np.testing.assert_array_equal(positions[2],positions[3])
        # Unblind the recorded instruction only for scoring and restoring history.
        true=labels[i]-1
        matched=np.array_equal(positions[true],real)
        if matched:np.testing.assert_array_equal(distributions[true],actual)
        state=worlds[true]
        yield dict(event=i-w,classes=w,early=before,late=late,ideal=ideal,continuous=continuous,
                   recovered=vote(actual)[true],assigned=actual[true],support=int(count>0),
                   singleton=int(actual.max()==1),singleton_error=int(actual.max()==1 and actual[true]==0),
                   matched=int(matched),no_support=int(count==0),
                   less_than_upper=int(late<ideal-1.e-12),collisions=int(ideal<continuous))


def streams(ds,person,path):
    if ds=='Shin':
        seen=set()
        for z in jobs(path,[person]):
            if z[3]in seen:continue
            seen.add(z[3])
            _,_,_,d,x,m,T,start,_=extract(z)
            if start[1]!=0.:continue
            assert tuple(start)==(0.,0.)
            pos=np.array([q[0] for q in d.positions[:11]])[:,None]
            yield 'LR',Program(1,m,2047.5*.128/T),[q[:,None]for q in x],d.command,pos
    else:
        for b in stieger(BASE/'s119',person):
            a=b.active
            assert np.all(a.run[:13]==1)
            yield b.axis,Program(a.dim,750,54.6),a.x,a.command,np.array([z[0]for z in b.positions])


def unit(job):
    ds,p,path=job
    out=[]
    for n,(axis,*a)in enumerate(streams(ds,p,path)):
        for row in episode(*a):
            out.append(dict(dataset=ds,axis=axis,person=p,group=n,**row))
    return out


def summarize(t):
    prior=pd.concat([pd.read_csv(ROOT/'results/S119/movement/all.csv'),
        pd.read_csv(ROOT/'results/S116/all.csv').query("dataset=='Shin'")])
    prior=prior.query("kind=='cold' and lag=='next'").set_index(['dataset','axis'])
    results=[];checks=[]
    assert len(t)==83*8+598*6*8
    for (ds,axis),g in t.groupby(['dataset','axis']):
        ref=prior.loc[ds,axis]
        a=g.groupby('person').mean(numeric_only=True)
        assert len(g)==ref.events and len(a)==ref.people and g.groupby(['person','group']).size().eq(8).all()
        np.testing.assert_allclose([g.recovered.sum(),a.recovered.mean()*100,g.support.sum(),
              g.singleton.sum(),g.singleton_error.sum()],
              [ref.correct,ref.macro_correct,ref.support,ref.singleton,ref.singleton_error],rtol=0,atol=1e-8)
        checks.append(dict(dataset=ds,axis=axis,people=len(a),records=len(g)//8,events=len(g),
           worlds=int(g.classes.sum()),known=g.matched.sum(),support=g.support.sum(),incorrect_single=g.singleton_error.sum(),
           measured=a.recovered.mean(),historical=ref.macro_correct/100,early=a.early.mean(),late=a.late.mean(),
           continuous=a.continuous.mean(),upper=a.ideal.mean(),collisions=g.collisions.sum(),below=g.less_than_upper.sum()))
        results.append(dict(dataset=ds,axis=axis,**assess((a.late-a.early).to_numpy(),579)))
    s=pd.DataFrame(results);s['holm']=holm(s.p_sign)
    tab(579,'effects',s);tab(579,'coverage',checks)
    print(pd.DataFrame(checks).to_string(index=False))


def run():
    path,_=source(BASE/'shin')
    arg=[(ds,i,path)for ds,n in [('Shin',10),('Stieger',62)]for i in range(1,n+1)]
    DEST.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3)as ex:t=pd.DataFrame([r for rows in ex.map(unit,arg)for r in rows])
    f=DEST/'event_checks.csv.gz'
    t.to_csv(f,index=False,compression={'method':'gzip','mtime':0})
    tab(579,'seal',[dict(rows=len(t),sha=digest(f))])
    summarize(t)


if __name__=='__main__':run()
