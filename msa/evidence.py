# -*- coding: utf-8 -*-
"""Acoustic contrasts plus a word-local residual of relative articulation evidence."""
import numpy as np
def orbit(v,r,s):
    a=v-v.mean(1,keepdims=True)
    cross=np.stack([np.einsum('ni,nij->nj',np.roll(a,i,1),r)for i in range(3)],1)
    return cross/np.sqrt(np.mean(cross**2,1,keepdims=True)+(.10*s[:,None])**2+1.e-10)
def cue(c):
    d=c.diagonal(axis1=1,axis2=2)
    d=d-d.mean(1,keepdims=True)
    return d/np.sqrt(6*(1.+np.sum(d*d,1,keepdims=True)))
def rotate_indices(x,shift):
    return x[np.arange(len(x))[:,None],(np.arange(3)[None,:]-shift[:,None])%3]
def pair(q,i=0,j=0,view='true',random_shift=None):
    val=[]
    for k in ('9','15'):
        if k=='15'and not q.L.any():break
        g=q.g if k=='9'else q.g[q.L]
        c,v,y,a=(q.z[k+f].astype('f8')for f in ('C','U','Y','onlyA'))
        if i or j:
            c=np.roll(c,(i,j),axis=(1,2));v=np.roll(v,i,axis=1)
            y=np.roll(y,j,axis=1);a=np.roll(a,i,axis=1)
        h=cue(c)
        if view=='reverse':h=-h
        elif view=='left':h=np.roll(h,-1,1)
        elif view=='right':h=np.roll(h,1,1)
        elif view=='placebo':h=rotate_indices(h,random_shift if k=='9'else random_shift[q.L])
        elif view not in ('true','mute'):raise KeyError(view)
        assert np.allclose(h.sum(1),0,atol=1e-11)and np.min(h+1/3)>=-1.e-10
        val.append((orbit(v,y-a,q.scale[g])[:,0],orbit(h,y-a,q.scale[g])[:,0]))
    outputs=[]
    for k in range(2):
        s=val[0][k];l=s.copy()
        if len(val)>1:l[q.L]=val[1][k]
        outputs.append(np.column_stack([.5*(s+l),.5*(s-l)]))
    return tuple(outputs)
def fit(a,l,m):
    x=a[m];y=l[m];mu=x.mean(0);e=y.mean(0)
    sigma=x.std(0).clip(1.e-6)
    x=(x-mu)/sigma
    G=x.T@x
    coef=np.linalg.solve(G+max(1.e-8,np.trace(G)/len(G))*np.eye(G.shape[0]),x.T@(y-e))
    return dict(mu=mu,e=e,sd=sigma,w=coef)
def residual(a,l,p):
    return l-p['e']-((a-p['mu'])/p['sd'])@p['w']
def local(a,l,p):
    return np.column_stack([a,residual(a,l,p)]).astype('f4')
def selftest():
    rng=np.random.default_rng(391)
    c=rng.normal(size=(256,3,3));c=c-c.mean(1,keepdims=True)-c.mean(2,keepdims=True)+c.mean((1,2),keepdims=True)
    d=cue(c)
    assert (abs(d.sum(1))<1e-12).all() and (d+1/3>=0).all() and (-d+1/3>=0).all()
    np.testing.assert_allclose(cue(-c),-d,atol=1e-12)
    np.testing.assert_allclose(cue(np.zeros_like(c)),0,atol=1e-12)
    a=rng.normal(size=(256,14));l=rng.normal(size=(256,14));idx=np.arange(256)<180
    p=fit(a,l,idx)
    key=local(a,l,p);r=key.copy()
    l[~idx]*=10
    for k,v in fit(a,l,idx).items():np.testing.assert_array_equal(p[k],v)
    np.testing.assert_array_equal(key[idx],local(a,l,p)[idx])
    assert r.shape==(256,28)
if __name__=='__main__':selftest()
