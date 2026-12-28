from pathlib import Path
import numpy as np
def softmax(v):
    x=np.exp(v-v.max(-1,keepdims=True))
    return x/x.sum(-1,keepdims=True)
def rate_map(x,k):
    """Expectation of the nearest-grid prediction under compact symmetric raised cosine jitter."""
    assert isinstance(k,(int,np.integer)) and k>=1
    v=np.asarray(x,float);s=v*(2*np.pi*k)
    raw=v-np.sin(s)/(2*np.pi*k)
    # A series avoids cancellation for classifications close to zero.
    small=abs(s)<1.e-3
    tiny=v[small];q=s[small]*s[small]
    raw[small]=tiny*q*(1./6-q/120+q*q/5040)
    exact=abs(v*2*k-np.rint(v*2*k))<1.e-14
    raw[exact]=v[exact]
    return raw
class Readout:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as w:self.weights={k:w[k] for k in w.files}
        self.k=int(self.weights['lattice'])
        self.mu=self.weights['mu']
    def pool(self,features):
        pred={};b=self.weights
        for name in ('T','A','V','Tword','Aword'):
            z=np.asarray(features[name],float)
            x=((z-b['r_'+name+'0'])/b['r_'+name+'1']).clip(-5,5)
            pred[name]=np.column_stack([b['r_'+name+'2']+x@b['r_'+name+str(idx)] for idx in (3,4)])
        return pred
    def risk(self,p0,x):
        p0=np.asarray(p0,float);sg=np.tanh(p0/.35)
        feats=[np.ones_like(p0)*.2,np.tanh(p0/.6)*.2,p0*.12,np.tanh(abs(p0))*.15,abs(p0)*.10,
           np.exp(-.5*(p0/.4)**2)*.15,(abs(p0)>1).astype(float)*.08]
        for name in ['T','A','V','Tword','Aword']:
            for b in (0,9):
                v=[x[name][:,b+j,None] for j in range(9)]
                vals=[(v[0]-p0)*.16,(v[1]-abs(p0))*sg*.12,sg*v[2]*.3,
                    sg*v[3]*.23,(v[4]-sg)*.16,v[5],v[6]*sg,v[7]*.75,v[8]*sg*.75]
                feats.extend([np.broadcast_to(t,p0.shape).clip(-.6,.6) for t in vals])
        return (np.stack(feats,axis=-1)@self.weights['residual']).clip(-.25,.25)
    def predict_class(self,p0,x,with_context):
        p=p0.ravel()
        f=np.column_stack([p,abs(p),np.tanh(2*p),np.exp(-abs(p)*2),np.minimum(p,0)**2,np.maximum(p,0)**2,
            np.exp(-((abs(p)-.5)/.26)**2),np.exp(-((abs(p)-.9)/.41)**2)])
        name='richer_' if with_context else 'score_'
        if with_context:
            c=np.column_stack([x[q][:,[0,1,2,3,4,9,10,11,12,13]] for q in ('T','A','V','Tword','Aword')])
            f=np.column_stack([f,np.repeat(c,p0.shape[1],axis=0)])
        z=self.weights
        logits=((f-z[name+'m'])/z[name+'d']).clip(-5,5)@z[name+'c'].T+z[name+'b']
        return softmax(logits).reshape(*p0.shape,3)
    def prepare(self,features,p0,masked,strata_prob,fallback,preprojected=False):
        """One row per sentence. p0 shape [sentences, networks], masked [...,3], strata_prob [...,2,3].
        Calling with just one sentence and one network is supported. T/A/V and matched-word
        summaries are individual features. No per-video statistics are required.
        """
        assert p0.ndim==2 and masked.shape==(*p0.shape,3) and strata_prob.shape==(*p0.shape,2,3)
        x=features if preprojected else self.pool(features)
        avg=masked.mean(-1)
        p=strata_prob.mean(-2);rp=self.risk(p0,x)
        remain=np.sign(rp)*(p0+rp-avg)
        direct=np.sign(rp)*np.clip(remain,0.,abs(rp))
        guard=np.where(direct*avg<0,1-p[...,2],1.)
        move=guard*direct
        move=np.where(move*avg<0,np.sign(move)*np.minimum(abs(avg),abs(move)),move)
        move[fallback]=0.
        bg=avg+move
        simple=self.predict_class(p0,x,False);conditional=self.predict_class(p0,x,True)
        nom=simple @ self.mu;den=conditional @ self.mu
        u=((den-nom)/np.maximum(nom,1.e-4)).clip(-.3,.3)
        adj=bg*(u.clip(max=0)*self.weights['coef'][0]+u.clip(min=0)*self.weights['coef'][1])
        adj=adj.clip(-.2,.2);adj[fallback]=0.
        # The simpler diagnostic uses the strong-class change only.
        da=conditional[...,2]-simple[...,2]
        h=.5*bg*np.clip(da/(simple[...,2]+.2),-.5,.5)
        sh=(h*np.where(da<0,self.weights['simple'][2],self.weights['simple'][3])).clip(-.20,.20)
        sh[fallback]=0.
        return dict(original=avg,branches=masked,center=bg+adj,simple=bg+sh,
            delta_motion=move,delta_mass=adj,delta_simple=sh,prior=simple,post=conditional,
            p_zero=p[...,0],fb=fallback.copy())
    def predict(self,ctx,local=None,observed=None,shifted=None,swap=False,mode='merged',smooth=True):
        """Controls share ctx. Set local=None for local-off. Set swap=True AND supply
        the shifted raw local increment to evaluate the matched random condition.
        Each array is [draws, sentences, networks, 3]. The unit is one frozen score."""
        base=ctx['simple'] if mode=='simple' else ctx['center']
        out=base.copy()[None]
        if local is not None:
            if local.ndim==3:local=local[None]
            assert observed.shape==shifted.shape and observed.shape[-1]==3 and local.shape[-3:]==observed.shape[-3:]
            a=observed.mean(-1);b=shifted.mean(-1)
            rms=np.sqrt((a*a+b*b+(a+b)**2)/3)
            w=abs(ctx['branches']-ctx['original'][...,None]).mean(-1)
            gamma=np.clip(np.sqrt(w[None]/(rms+1.e-8))-1.,0.,3.)*(1-ctx['p_zero'][None])
            out=out+local.mean(-1)+gamma*(b if swap else a)
        if smooth:out=rate_map(out,self.k)
        out[:,ctx['fb']]=ctx['original'][None,ctx['fb']]
        if not np.isfinite(out).all():raise ValueError('Nonfinite score')
        return out
