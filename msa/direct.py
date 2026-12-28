"""Absolute-strength regression and the matched-grid readout on authorized derived inputs."""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from .frozen import rate_map

BLOCKS=('T','A','V','Tword','Aword')

def field(s, features, rich):
    """s is [utterance, seed]; five train-derived summaries have at least 14 columns each."""
    v=s.ravel()
    base=np.column_stack([v,abs(v),np.tanh(2*v),np.exp(-abs(v)*2),
                          np.minimum(v,0)**2,np.maximum(v,0)**2,
                          np.exp(-((abs(v)-.5)/.26)**2),np.exp(-((abs(v)-.9)/.41)**2)])
    if not rich:
        return base
    x=np.column_stack([features[b][:,[0,1,2,3,4,9,10,11,12,13]] for b in BLOCKS])
    return np.column_stack([base,np.repeat(x,s.shape[1],axis=0)])

def ridge(train, y, query):
    """A training-only standardized ridge fit with unpenalized intercept."""
    mu=train.mean(0)
    sd=train.std(0).clip(min=1.e-5)
    f=((train-mu)/sd).clip(-5,5)
    x=((query-mu)/sd).clip(-5,5)
    fc=f-f.mean(0)
    beta=np.linalg.solve(fc.T@fc+60.*np.eye(fc.shape[1]),fc.T@(y-y.mean()))
    return np.clip((x-f.mean(0))@beta+y.mean(),0,3)

def estimate(s, features, y, folds, video, new_s, new_features):
    """Fit two heads. Return out-of-fold train and evaluation scores without using evaluation labels."""
    n,k=s.shape
    assert len(y)==len(folds)==len(video)==n
    assert len(np.unique(folds))>=2
    assert np.isfinite(s).all() and np.max(abs(y))<=3
    yy=np.repeat(abs(y),k)
    estimates=[]
    for rich in [False,True]:
        f=field(s,features,rich)
        test=field(new_s,new_features,rich)
        oof=np.full(len(f),np.nan)
        for j in np.unique(folds):
            q=folds==j
            if set(video[q]) & set(video[~q]):
                raise ValueError('Training and holdout share a video.')
            keep=np.repeat(q,k)
            oof[keep]=ridge(f[~keep],yy[~keep],f[keep])
        assert np.all(np.isfinite(oof))
        estimates.append((oof.reshape(s.shape),ridge(f,yy,test).reshape(new_s.shape)))
    return estimates

def ratio(simple, conditional):
    return np.clip((conditional-simple)/np.maximum(simple,1e-4),-.3,.3)

def fit_gains(background, y, rel):
    """Smooth absolute risk plus one-sided group risk penalties on training folds."""
    n,s=background.shape
    r=(background-y[:,None]).ravel()
    X=np.stack([background*rel.clip(max=0),background*rel.clip(min=0)],-1).reshape(-1,2)
    g=np.where(y==0,0,np.where(abs(y)<1,1,2))
    if set(g)!={0,1,2}:
        raise ValueError('All three strength strata must occur in training.')
    w=np.stack([np.repeat(g==j,s)/((g==j).sum()*s) for j in range(3)])
    reference=w @ np.hypot(r,.02)
    def cost(b):
        e=r+X@b
        z=np.hypot(e,.02)
        gap=(w@z-reference)/.001
        loss=z.mean()+.001/3*np.logaddexp(0.,gap).sum()+.0005*b@b
        grad=X.T@((1/len(z)+(expit(gap)/3)@w)*e/z)+.001*b
        return loss,grad
    result=minimize(cost,[0.,0.],jac=True,method='L-BFGS-B',bounds=[(0.,1.)]*2,
                    options=dict(ftol=1.e-12,gtol=1.e-9,maxls=60))
    if not result.success:
        raise RuntimeError(result.message)
    return result.x

def corrected_center(background,rel,coeff):
    scale=coeff[0]*rel.clip(max=0)+coeff[1]*rel.clip(min=0)
    return background+(background*scale).clip(-.20,.20)

def predict_grid(grid,branches,zero_prob,center,k):
    """Grid [draw, audio-position, video-position, utterance]. All controls share center."""
    if grid.ndim!=4 or grid.shape[1:3]!=(3,3) or branches.shape!=(grid.shape[-1],3):
        raise ValueError('Unexpected input layout')
    h=grid-grid.mean(1,keepdims=True)-grid.mean(2,keepdims=True)+grid.mean((1,2),keepdims=True)
    b=branches.mean(1)
    width=abs(branches-b[:,None]).mean(1)
    scale=np.sqrt((h[:,0]**2).mean(1))
    gain=(np.sqrt(width/(scale+1.e-8))-1).clip(0.,3.)*(1-zero_prob)
    outputs={'off':rate_map(center,k)}
    for j,name in enumerate(['true','shift_forward','shift_backward']):
        outputs[name]=rate_map(center+grid[:,0,j]-b+gain*h[:,0,j],k)
    return outputs
