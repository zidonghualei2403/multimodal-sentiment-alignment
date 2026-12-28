"""Temporal interaction operators. Inputs are arrays, no model downloads or sample labels."""
import numpy as np

def roll_word(v,sh):
    # k>0 shifts the last k slots to the front
    order=(np.arange(3)[None,:]-sh[:,None])%3
    return v[np.arange(len(v))[:,None],order]
def orbit(q,r,scale):
    m=q.mean(axis=1,keepdims=True)
    xyz=np.stack([np.einsum('ni,nij->nj',np.roll(q,k,axis=1)-m,r) for k in range(3)],axis=1)
    feat=xyz/np.sqrt((xyz*xyz).mean(1,keepdims=True)+(.1*scale[:,None,:])**2+1.e-10)
    assert np.isfinite(feat).all() and abs(feat.sum(1)).max(initial=0)<1.e-7
    return feat
H0=np.array([[-1/np.sqrt(2),-1/np.sqrt(6)],[0,2/np.sqrt(6)],[1/np.sqrt(2),-1/np.sqrt(6)]],float)
MODES={'legacy':('row',False),'audio':('audio',False),'audio_order':('audio',True),
       'rotate':('rotate',False),'new':('rotate',True)}
def angle(B,C):
    G=H0.T@C@H0;clock=H0.T@B@H0
    # maximize <R,G+kI>, det R=+1. Clock affects the penalty only.
    twice=np.sqrt(2.)*(np.linalg.norm(G,axis=(1,2))+np.linalg.norm(clock,axis=(1,2)))+1.e-12
    b=G[:,1,0]-G[:,0,1];a=G[:,0,0]+G[:,1,1]+twice
    return np.arctan2(b,a)
def rotate(Y,t):
    p=H0.T@Y
    c=np.cos(t)[:,None];s=np.sin(t)[:,None]
    return H0 @ np.stack([c*p[:,0]-s*p[:,1],s*p[:,0]+c*p[:,1]],axis=1)
def value(q,sz,action,ii=0,jj=0):
    z=q.z
    ix=q.g if sz=='9' else q.g[q.L]
    B,C,U,Y,A=[np.asarray(z[sz+k],dtype='f8')for k in ('B','C','U','Y','onlyA')]
    if ii or jj:
        U=np.roll(U,ii,axis=1);A=np.roll(A,ii,axis=1);Y=np.roll(Y,jj,axis=1)
        C=np.roll(C,(ii,jj),axis=(1,2))
    if action=='row':
        t=C+B;K=np.exp(t-t.max(2,keepdims=True));K/=K.sum(2,keepdims=True)
        U=(U[:,None,:]@K)[:,0]
    elif action=='audio':pass
    elif action in ('rotate','reverse','lip1','lip2'):
        if action in ('lip1','lip2'):C=np.roll(C,1 if action=='lip1'else -1,axis=2)
        ang=angle(B,C)
        Y=rotate(Y,-ang if action=='reverse' else ang)
    elif action in ('column','renorm'):
        t=C+B;K=np.exp(t-t.max(2,keepdims=True));K/=K.sum(2,keepdims=True)
        z0=U-1/3;d=(z0[:,None]@K)[:,0]
        if action=='renorm':
            d=d*(np.linalg.norm(z0,axis=1)/np.maximum(1.e-12,np.linalg.norm(d,axis=1)))[:,None]
        U=1/3+d
    else:raise ValueError(action)
    return orbit(U,Y-A,q.scale[ix])
def scales(q,action,ii=0,jj=0):
    S=value(q,'9',action,ii,jj);L=S.copy()
    if q.L.any():L[q.L]=value(q,'15',action,ii,jj)
    return S,L
def encode(s,l,order):
    mid=.5*(s+l);delta=.5*(s-l)
    if not order:delta=abs(delta)
    return np.concatenate([mid,delta,mid*delta,s*l],axis=-1).astype('f')
def words(q,mode,action=None,ii=0,jj=0):
    a,order=MODES[mode]
    s,l=scales(q,action or a,ii,jj)
    return encode(s[:,0],l[:,0],order)
