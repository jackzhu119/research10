"""Recover a complete covariance interval after one externally identified loss.

This research interface uses the same independent [-2,+1) seconds as
mi_replay. For continuous recordings filter continuously upstream instead.
Supply exactly the samples available at each stage. Call lose(site) at
the first invalid input tick BEFORE sending that sample. There is no
detection or correction for a damaged common reference or bridge.

A row restriction R commutes with independent filter states and decimation.
For a sample count n, mean m and centered scatter C, deletion needs only
n, Rm, R C R'. Merging non-overlapping blocks uses the exact parallel
variance formula. Thus a failure during the readout interval needs no
replay buffer, missing-waveform imputation or rewarming of surviving sites.
Only numerical roundoff can distinguish it from a six-site trial started
at the same absolute tick. This guarantees implementation equivalence,
not correct classification or suitability for live clinical control.
"""
from functools import lru_cache
from copy import copy
import numpy as np
from scipy.linalg import helmert
from mi_replay import Stream,SEVEN,norm,finite


@lru_cache(maxsize=32)
def _template(names,fs):
    return Stream(names,fs)


def _empty(names,fs):
    # Share immutable coefficients, never mutable state.
    h=copy(_template(tuple(names),fs))
    h.state=[None,None]
    h.names=list(names)
    return h


class Trial:
    """Known loss at an arbitrary input sample in one independent trial."""
    def __init__(self,fs):
        if isinstance(fs,(bool,np.bool_))or not isinstance(fs,(int,np.integer))or fs<=80:
            raise ValueError('Integer input frequency above 80 Hz required')
        self.fs=int(fs)
        self._clock=_empty(SEVEN,self.fs)
        self._n=0
        self._dropped=None
        self._scatter=np.zeros((7,7))
        self._mean=np.zeros(7)

    @property
    def channels(self):
        return tuple(self._clock.names)

    @property
    def tick(self):
        return self._clock.count

    @property
    def readout_samples(self):
        return self._n

    @property
    def lost(self):
        return self._dropped

    @property
    def numeric_bytes(self):
        """Mutable floating arrays only. Excludes incoming chunk, coefficients,
        model parameters, temporaries, integer counters and object overhead.
        """
        return self._mean.nbytes+self._scatter.nbytes+sum(
              x.nbytes for x in self._clock.state if x is not None)

    def lose(self,site):
        site=str(site).upper().strip()
        if self.lost is not None or site not in self.channels:
            raise ValueError('Exactly one known physical site may be removed')
        ix=np.flatnonzero(np.array(self.channels)!=site)
        kept=[self.channels[i]for i in ix]
        w=_empty(kept,self.fs)
        w.count=self.tick
        w.state=[None if z is None else z[:,ix,:].copy()for z in self._clock.state]
        self._clock=w
        self._mean=self._mean[ix].copy()
        self._scatter=self._scatter[np.ix_(ix,ix)].copy()
        self._dropped=site

    def push(self,chunk,channels,start):
        """Contiguous sample tick, canonical order. Send only surviving leads."""
        if not isinstance(start,(int,np.integer))or isinstance(start,(bool,np.bool_))or start!=self.tick:
            raise ValueError('Chunk is missing, duplicated or out of order')
        if tuple(str(u).strip().upper()for u in channels)!=self.channels:
            raise ValueError('Incorrect physical site order')
        x=finite(chunk)
        if x.ndim!=2 or x.shape[0]!=len(self.channels)or x.shape[1]<1 or start+x.shape[1]>3*self.fs:
            raise ValueError('Need physical sites x samples within the trial')
        stride=self._clock.stride
        first=(self.tick+stride-1)//stride
        y=self._clock.push(x)[:,max(0,2*self._clock.rate-first):]
        d=y.shape[1]
        if not d:return
        mean=y.mean(axis=1)
        z=y-mean[:,None]
        delta=mean-self._mean
        self._scatter+=z@z.T+(self._n*d/(self._n+d))*np.outer(delta,delta)
        self._mean+=delta*(d/(self._n+d))
        self._n+=d

    def covariance(self):
        if self.tick!=3*self.fs or self._n!=self._clock.rate:
            raise ValueError('Incomplete interval')
        h=helmert(len(self.channels))
        z=h@self._scatter@h.T
        return norm((z+z.T)*.5)

    def predict(self,model):
        """A Replay prepared once from independent pre-task quiet samples."""
        m=model.activate(self.lost)
        if tuple(m.names)!=self.channels:raise ValueError('Model sites differ')
        return float(m.predict(self.covariance()[None])[0])
