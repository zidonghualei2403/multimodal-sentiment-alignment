# -*- coding:utf-8 -*-
"""Condition on the utterance and scale support. No target, source outcome, speaker ID or transcript required."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from .evidence import cue,orbit,local
def mapping(q):
    g=q.g;L=q.L;N=len(g)
    u=q.z['9U'].astype(float)
    ul=np.zeros_like(u);ul[L]=q.z['15U']
    donor=np.arange(N)
    cost=np.zeros(N);uniform=np.zeros(N)
    order=np.lexsort((np.arange(N),L.astype(int),g))
    b=np.array([0,*list(1+np.flatnonzero((np.diff(g[order])!=0)|(np.diff(L[order].astype(int))!=0))),N])
    for l,r in zip(b[:-1],b[1:]):
        group=order[l:r];m=len(group)
        if m<2:continue
        which=[u[group]]+([ul[group]]if L[group[0]]else [])
        distances=np.mean([np.sum((z[:,None,:]-z[None,:,:])**2,axis=-1) for z in which],0)
        uniform[group]=distances.sum(1)/(m-1)
        np.fill_diagonal(distances,np.inf)
        a0,b0=linear_sum_assignment(distances)
        assert np.all(a0!=b0)and np.isfinite(distances[a0,b0]).all()
        donor[group[a0]]=group[b0];cost[group[a0]]=distances[a0,b0]
    np.testing.assert_array_equal(g,g[donor]);np.testing.assert_array_equal(L,L[donor])
    np.testing.assert_array_equal(np.sort(donor),np.arange(N))
    assert cost.sum()<=uniform.sum()+1.e-10
    change=donor!=np.arange(N)
    inv=np.full(N,-1,int);inv[L]=np.arange(int(L.sum()))
    dlong=inv[donor[L]]
    np.testing.assert_array_equal(np.sort(dlong),np.arange(int(L.sum())))
    count=np.bincount(g[change],minlength=q.n)
    return dict(donor=donor,long_donor=dlong,swapped=count,movable=change,optimal=cost,random=uniform)
def cues(h,donor):
    swapped=h[donor];length=np.linalg.norm(h,axis=1,keepdims=True);other=length[donor]
    ok=(length>1.e-12)&(other>1.e-12)
    direction=np.where(ok,swapped*length/np.maximum(other,1.e-12),h)
    mag=np.where(ok,h*other/np.maximum(length,1.e-12),h)
    static=donor==np.arange(len(h))
    direction[static]=h[static];mag[static]=h[static]
    np.testing.assert_allclose(np.linalg.norm(direction,axis=1,keepdims=True),length,atol=1.e-11,rtol=0)
    np.testing.assert_allclose(np.linalg.norm(mag,axis=1,keepdims=True),np.where(ok,other,length),atol=1.e-11,rtol=0)
    return dict(true=h,swap=swapped,direction=direction,magnitude=mag)
def features(q,p,match):
    N=len(q.g);order=['true','swap','direction','magnitude']
    grids={key:np.empty((3,3,N,28),dtype='f4')for key in order}
    for i,j in np.ndindex(3,3):
        response=[]
        for size in ('9','15'):
            g=q.g if size=='9'else q.g[q.L]
            c,u,Y,A=[q.z[size+k].astype('f8')for k in ('C','U','Y','onlyA')]
            c=np.roll(c,(i,j),axis=(1,2))
            u=np.roll(u,i,1);Y=np.roll(Y,j,1);A=np.roll(A,i,1)
            vec=cue(c);sigs=cues(vec,match['donor' if size=='9'else 'long_donor'])
            out={name:orbit(v,Y-A,q.scale[g])[:,0]for name,v in sigs.items()}
            out['a']=orbit(u,Y-A,q.scale[g])[:,0];response.append(out)
        def merge(n):
            s=response[0][n];l=s.copy()
            l[q.L]=response[1][n]
            return np.column_stack([.5*(s+l),.5*(s-l)])
        a=merge('a')
        for key in order:
            grids[key][i,j]=local(a,merge(key),p)
            np.testing.assert_array_equal(grids[key][i,j,:,:14],grids['true'][i,j,:,:14])
            np.testing.assert_array_equal(grids[key][i,j,~match['movable']],grids['true'][i,j,~match['movable']])
    return grids
