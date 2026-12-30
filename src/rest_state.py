"""S650. Two fixed research protocols for quiet-calibrated, pooled margins.

A known single loss already present throughout quiet uses one mask-specific
population model. Seven valid sites at quiet instead allow an intact readout
or later, externally identified single loss. Keep the sensor reference fixed.
No loss identification or clinical use. Excludes per-fold outputs.
Forenzo & He (2023), doi:10.1184/R1/23677098.v1, CC BY 4.0, adapted as
five training folds on seven six-site subsets and one seven-site subset.
https://creativecommons.org/licenses/by/4.0/
"""
from pathlib import Path
from hashlib import sha256
import json,io,argparse
import numpy as np
from mi_replay import SEVEN,Head,Replay,finite,rest,epochs,pack,unpack,check,branch,lift


def sites(missing):
    if missing is not None and missing not in SEVEN:
        raise ValueError('Declare one missing physical site in the canonical montage')
    return [s for s in SEVEN if s!=missing]


def rate(f):
    if isinstance(f,(bool,np.bool_)) or not isinstance(f,(int,np.integer,float,np.floating)) or not np.isfinite(f) or int(f)!=f or f<=80:
        raise ValueError('An integer sample rate above 80 Hz is required')
    return int(f)


def exact(z,keys):
    if sorted(z.files)!=sorted(keys.split()):
        raise ValueError('Expected only '+keys)


class Model:
    """External, fixed population parameters. d=5 is indexed by omitted site."""
    def __init__(self,path):
        contents=Path(path).read_bytes()
        self.sha=sha256(contents).hexdigest()
        with np.load(io.BytesIO(contents),allow_pickle=False)as z:
            exact(z,'tri scale d channels')
            self.d=z['d'].item()
            if self.d not in (5,6)or z['channels'].tolist()!=SEVEN:
                raise ValueError('Wrong population montage')
            if self.d==6:
                self.head=Head(z['tri'],z['scale'],6)
            else:
                self.inv=unpack(z['tri'],5)
                self.scale=finite(z['scale'])
                if self.inv.shape!=(7,5,2,5,5)or self.scale.shape!=(7,5)or self.scale.min()<=0 or np.linalg.eigvalsh(self.inv).min()<=0:
                    raise ValueError('Invalid six-site models')

    def direct(self,c,missing):
        """Mean of five margins computed on the six-site montage."""
        j=SEVEN.index(missing)
        b=self.inv[j,:,:,None]
        z=.9*c+.1*np.eye(5)/5
        dist=np.square(np.log(np.maximum(np.linalg.eigvalsh(b@z@b),1.e-12))).sum(-1)
        return ((dist[:,0]-dist[:,1])/self.scale[j,:,None]).mean(0)


class State:
    """Only the participant-specific pooled coefficients and model binding persist."""
    version='S650.1'

    def __init__(self,model,values,fs,missing=None):
        self.model=model
        self.values=finite(values).copy()
        self.fs=rate(fs)
        self.missing=missing
        if model.d!=len(sites(missing))-1:
            raise ValueError('Wrong model for the quiet montage')
        if self.values.shape!=((1,)if missing else (29,)):
            raise ValueError('Invalid personal coefficients')
        if not missing and np.linalg.eigvalsh(unpack(self.values[:21],6)).min()<=0:
            raise ValueError('Invalid precision')
        self.values.flags.writeable=False

    @classmethod
    def prepare(cls,model,quiet,fs,missing=None):
        if model.d!=len(sites(missing))-1:
            raise ValueError('Quiet montage and model disagree')
        if missing:
            v=[model.direct(check(quiet,5,20),missing).sum()/52.]
        else:
            ref=Replay.prepare(model.head,quiet,rest_ready=True)
            v=np.r_[pack(ref.q),ref.bias.mean(),ref.offset.mean(1)]
        return cls(model,v,fs,missing)

    @classmethod
    def calibrate(cls,model,x,names,fs,missing=None):
        return cls.prepare(model,rest(x,names,rate(fs),sites(missing)),fs,missing)

    def predict(self,c,missing=None):
        names=sites(missing)
        if self.missing is not None:
            if self.missing!=missing:raise ValueError('Use the same omitted site as at calibration')
            score=self.model.direct(check(c,5),missing)-self.values[0]
        else:
            z=check(c,len(names)-1)
            shift=21
            if missing:
                z=lift(z,*branch(unpack(self.values[:21],6),missing)[1:])
                shift+=1+SEVEN.index(missing)
            score=self.model.head.raw(z).mean(0)-self.values[shift]
        return finite(score)

    def waveform(self,x,names,fs,missing=None):
        if rate(fs)!=self.fs:raise ValueError('Sample rate changed')
        return self.predict(epochs(x,names,self.fs,sites(missing)),missing)

    def serialized(self):
        with io.BytesIO()as f:
            np.savez_compressed(f,values=self.values,fs=self.fs,missing=self.missing or '',
                                model=self.model.sha,version=self.version)
            return f.getvalue()

    def save(self,path):
        blob=self.serialized()
        with Path(path).open('xb')as f:f.write(blob)

    @classmethod
    def load(cls,model,path):
        with np.load(path,allow_pickle=False)as z:
            exact(z,'values fs missing model version')
            if z['version'].item()!=cls.version or z['model'].item()!=model.sha:
                raise ValueError('Wrong version or population weights')
            site=z['missing'].item()
            if not isinstance(site,str):raise ValueError('Invalid site field')
            return cls(model,z['values'],z['fs'].item(),site or None)


def main():
    p=argparse.ArgumentParser(description='Research replay of pooled decisions. No fault detection.')
    sub=p.add_subparsers(dest='action',required=True)
    for name,fields in [('prepare','weights data state'),('predict','weights state data')]:
        a=sub.add_parser(name)
        for field in fields.split():a.add_argument(field)
        a.add_argument('--missing',type=str.upper,choices=SEVEN,
                       help='only for an absent physical lead in the supplied data')
    args=p.parse_args()
    model=Model(args.weights)
    with np.load(args.data,allow_pickle=False)as z:
        prepare=args.action=='prepare'
        exact(z,'names fs rest'if prepare else 'names fs epochs')
        names=z['names'].tolist();fs=z['fs'].item()
        if prepare:
            s=State.calibrate(model,z['rest'],names,fs,args.missing)
            s.save(args.state)
            print(json.dumps(dict(sites=len(names),values=s.values.size,missing=args.missing)))
        else:
            s=State.load(model,args.state)
            margin=s.waveform(z['epochs'],names,fs,args.missing)
            print(json.dumps(dict(margin=margin.tolist(),hand=np.where(margin>0,'right','left').tolist())))


if __name__=='__main__':main()
