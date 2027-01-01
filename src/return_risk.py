"""Retrospective check for a returning user's frozen binary decoder.

Arrays have shape (people, 2 records, heads, 2 cues). Each risk p and
empirical error rate e must refer to the same binary decision rule held
fixed across the two records. This is a paired analysis. A score for data
actually used to train the head is not an independent earlier assessment.
"""
import numpy as np
from quiet_risk import brier


def checked(p,e):
    p,e=np.asarray(p,float),np.asarray(e,float)
    if (p.ndim!=4 or p.shape!=e.shape or p.shape[1]!=2 or p.shape[3]!=2 or
        not p.size or any(not np.isfinite(z).all()or z.min()<0 or z.max()>1 for z in (p,e))):
        raise ValueError('Expected bounded probabilities by person, two assessments, head and two sides')
    return p,e


def changes(p,e):
    """Brier losses and crossed-time contrasts per person, head and cue."""
    p,e=checked(p,e)
    a,b=p[:,0],p[:,1]
    u,v=e[:,0],e[:,1]
    dp=b-a;de=v-u
    updated=np.clip(u+dp,0,1)
    r={'stored':brier(a,v),'fresh':brier(b,v),'known':brier(u,v),'updated':brier(updated,v)}
    matched=(brier(a,u)+r['fresh'])/2
    crossed=(brier(b,u)+r['stored'])/2
    np.testing.assert_allclose(crossed-matched,dp*de,rtol=0,atol=1e-14)
    common=dp.mean(0)*de.mean(0)
    individual=(dp-dp.mean(0))*(de-de.mean(0))
    np.testing.assert_allclose(common+individual.mean(0),(dp*de).mean(0),rtol=0,atol=1e-14)
    return dict(**r,repeat_gain=r['stored']-r['fresh'],known_gain=r['known']-r['updated'],
                fresh_vs_known=r['known']-r['fresh'],updated_risk=updated,
                dp=dp,de=de,crossed=crossed,matched=matched,product=dp*de,
                individual=individual,common=common)


def permute_changes(p,e,draws=99999,seed=739):
    """Absolute centered change association, preserving within-person structure.

    Exchangeability of error changes across participants under the null is
    required. This association does not identify causes of change.
    """
    p,e=checked(p,e)
    n=len(p)
    if type(draws)!=int or draws<=0 or n<2:raise ValueError('Need people and a positive permutation count')
    def centered(x):
        z=(x[:,1]-x[:,0]).reshape(n,-1)
        return z-z.mean(0)
    a,b=centered(p),centered(e)
    cross=a@b.T/a.size
    obs=np.trace(cross)
    rng=np.random.default_rng(seed)
    hits=0
    for k in range(0,draws,2048):
        idx=np.arange(n)
        perms=rng.permuted(np.broadcast_to(idx,(min(draws-k,2048),n)),axis=1)
        vals=cross[idx,perms].sum(1)
        hits+=int((abs(vals)>=abs(obs)-1.e-15).sum())
    return dict(residual=float(obs),draws=draws,hits=hits,p_permutation=(1+hits)/(1+draws))
