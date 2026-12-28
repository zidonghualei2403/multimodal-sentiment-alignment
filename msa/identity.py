"""Decompose a doubly centered three-position matrix into cyclic components."""
import numpy as np
from .evidence import cue
def components(c):
    i,j=np.indices((3,3))
    a=(i-j)%3;b=(i+j)%3
    g=np.stack([c[:,a==t].mean(1)for t in range(3)],axis=1)
    h=np.stack([c[:,b==t].mean(1)for t in range(3)],axis=1)
    return g,h,g[:,a]+h[:,b]
def center(x):return x-x.mean(1,keepdims=True)
def values(c):
    g,h,m=components(c)
    diag=center(np.diagonal(c,axis1=1,axis2=2))
    rows=np.arange(3)
    ortho=float(abs((g[:,(rows[:,None]-rows[None,:])%3]*h[:,(rows[:,None]+rows[None,:])%3]).sum((1,2))).max())
    rec=float(abs(c-m).max())
    first=float(abs(diag-h[:,[0,2,1]]).max())
    cyc=0.;refl=0.;size=0.;ang=[]
    for j in (1,-1):
        t=cue(np.roll(c,j,axis=2))
        cyc=max(cyc,float(abs(t-np.roll(cue(c),-j,axis=1)).max()))
        size=max(size,float(abs(np.linalg.norm(t,axis=1)-np.linalg.norm(cue(c),axis=1)).max()))
    for z in [1,0,2]:
        take=np.diagonal(c[:,:,(z-rows)%3],axis1=1,axis2=2)
        refl=max(refl,float(abs(center(take)-g[:,(2*rows-z)%3]).max()))
    return dict(reconstruction=rec,orthogonality=ortho,diagonal=first,cyclic_inverse=cyc,cyclic_norm=size,reflection=refl)
