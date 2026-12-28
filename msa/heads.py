"""Word-level D and Z heads on frozen embeddings. Training is opt-in."""
import torch
from torch import nn
from torch.nn import functional as F

class PrePool(nn.Module):
    def __init__(self,mode='three',dim=96):
        super().__init__()
        self.mode=mode;self.dim=dim
        self.text=nn.Linear(1024,dim)
        self.speech=nn.Linear(1024,dim)
        self.face=nn.Linear(52,dim)
        self.time=nn.Linear(28,dim,bias=False)
        self.gate=nn.Linear(dim*2,dim)
        self.norm=nn.LayerNorm(dim)
        self.attend=nn.Sequential(nn.Linear(dim,32),nn.Tanh(),nn.Linear(32,1))
        self.latent=nn.Sequential(nn.Linear(2*dim,96),nn.GELU(),nn.Dropout(.30))
        self.aux=nn.Linear(96,3)
        self.regress=nn.Linear(96,3)
        self.drop=nn.Dropout(.16)
    def encode(self,t,a,v,local,mask):
        t=self.text(self.drop(t.float()));a=self.speech(self.drop(a.float()))
        vis=self.face(self.drop(v))
        ti=self.time(self.drop(local))
        # This gate sees word semantics and acoustics, never a previous score or label.
        gate=torch.sigmoid(self.gate(torch.cat([t,a],dim=-1)))
        token=self.norm(t+.40*a+.20*vis+.35*gate*ti)
        token=token.masked_fill(~mask.unsqueeze(-1),0.)
        # Local evidence modifies both values and their word-pooling probabilities.
        logit=self.attend(token).squeeze(-1).float().masked_fill(~mask,-torch.inf)
        alpha=torch.softmax(logit,-1)
        avg=token.sum(1)/mask.sum(1,keepdim=True)
        selected=(alpha.unsqueeze(-1)*token).sum(1)
        return self.latent(torch.cat([avg,selected],dim=-1).float())
    def forward(self,t,a,v,local,mask):
        h=self.encode(t,a,v,local,mask)
        scores=self.regress(h).float()
        aux=self.aux(h).float()
        # Learned continuous output and bounded weak/strong experts share the fused representation.
        # The neutral expert has an exact zero target, not a post-hoc threshold on the final score.
        prob=torch.softmax(aux,-1)
        joint=prob[:,1]*torch.tanh(scores[:,1])+prob[:,2]*3.*torch.tanh(scores[:,2])
        pred=scores[:,0] if self.mode=='none' else .55*scores[:,0]+.45*joint
        return pred,aux,joint
    def objective(self,outputs,y,reg):
        p,aux,joint=outputs
        loss=(p-y).abs().mean()
        if self.mode!='none':
            loss=loss+.12*F.cross_entropy(aux,reg)+.08*(joint-y).abs().mean()
        return loss

class Hurdle(PrePool):
    def __init__(self,mode):
        super().__init__(mode)
    def forward(self,t,a,v,loc,mask):
        h=self.encode(t,a,v,loc,mask)
        u=self.regress(h).float()
        aux=self.aux(h).float()
        pi=aux.softmax(-1)
        mu=u[:,0]
        # Median of p0*delta_0+(1-p0)*Logistic(mu,s). Condition the width on estimated weak mass.
        scales=.03+.80*torch.sigmoid(u[:,1:])
        width=(scales*aux[:,1:].softmax(-1)).sum(-1)
        mass=pi[:,0]
        rad=-width*torch.log((1-2*mass).clamp_min(1.e-6))
        pred=torch.where(mass>=.5,torch.zeros_like(mu),mu.sign()*F.relu(mu.abs()-rad))
        if self.mode=='none':pred=mu
        return pred,aux,(mu,width)
    def objective(self,x,y,reg):
        pred,aux,(mu,width)=x
        loss=(pred-y).abs().mean()
        if self.mode=='none':return loss
        z=(y-mu)/width
        nll=(F.softplus(z)+F.softplus(-z)+width.log())*(reg!=0).float()
        return loss+.12*F.cross_entropy(aux,reg)+.08*nll.mean()+.05*((mu-y).abs()*(reg!=0)).mean()
