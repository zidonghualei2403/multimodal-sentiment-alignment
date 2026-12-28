"""Paired loss and cluster intervals. A seed or perturbation is not an independent video."""
import numpy as np

def paired_losses(y, pred, reference):
    """pred and reference: [utterance, seed, init, draw] with broadcast-compatible draw axis."""
    y=np.asarray(y,float)
    p,r=np.asarray(pred,float),np.asarray(reference,float)
    if p.ndim!=4 or r.ndim!=4 or p.shape[0]!=len(y) or r.shape[:3]!=p.shape[:3]:
        raise ValueError('Use sentence, seed, initialization, draw in that order')
    return (abs(r-y[:,None,None,None])-abs(p-y[:,None,None,None])).mean((1,2,3))

def source_intervals(video, gain, repetitions=20000, seed=39010):
    """Per-sentence gains [n, contrasts]. One simultaneous family, not a global adjustment."""
    if gain.ndim!=2 or not np.isfinite(gain).all() or len(gain)!=len(video):
        raise ValueError('Check all gains and source IDs')
    names, ix, count=np.unique(video,return_inverse=True,return_counts=True)
    m=len(names)
    if m<2:
        raise ValueError('Need at least two source videos')
    totals=np.zeros((m,gain.shape[1]));np.add.at(totals,ix.ravel(),gain)
    mu=totals.sum(0)/len(gain)
    rng=np.random.default_rng(seed)
    draws=[]
    for i in range(0,repetitions,250):
        w=rng.multinomial(m,np.ones(m)/m,size=min(250,repetitions-i))
        draws.append((w@totals)/(w@count)[:,None])
    draws=np.vstack(draws)
    se=draws.std(axis=0,ddof=1)
    distances=abs(draws-mu)/np.where(se>1.e-12,se,np.inf)
    max_z=distances.max(axis=1)
    cutoff=np.quantile(max_z,.95)
    return dict(mean=mu,video_mean=(totals/count[:,None]).mean(0),lower=mu-cutoff*se,
                upper=mu+cutoff*se,se=se,max_z=max_z)

def choice_bounds(y,a,b):
    """Diagnostic label-aware lower bounds. Never use them as a test-time predictor."""
    y,a,b=np.broadcast_arrays(y,a,b)
    lo,hi=np.minimum(a,b),np.maximum(a,b)
    return np.minimum(abs(a-y),abs(b-y)),abs(y-np.clip(y,lo,hi))
