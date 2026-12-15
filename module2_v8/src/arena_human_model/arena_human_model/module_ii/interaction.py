"""Causal interaction evidence and a separate empirical interval for frozen point predictions."""
from collections import deque
import numpy as np
from scipy.special import softmax
from .long_horizon import LongEstimator
from .online_sde import norm
from ..io import ROOT
MODEL=ROOT/'models/interaction'
LAGS=(0.,.4,1.1,2.2,4.,6.)

def interaction_features(x,v,r,y,u):
    """Robot-relative, reflection-invariant. Never estimate body heading from a person's velocity."""
    dx=x[:,None]-r
    dist=norm(dx)
    unit=dx/np.maximum(.05,dist[...,None])
    known=np.isfinite(y)
    heading=np.column_stack([np.cos(y),np.sin(y)])
    heading[~known]=0.
    robot_speed=norm(u)
    radial=(unit*v[:,None]).sum(-1)
    approach=(unit*u).sum(-1)-radial
    along=(dx*heading).sum(-1)
    lateral=dx[:,:,1]*heading[:,0]-dx[:,:,0]*heading[:,1]
    ahead=(v@heading.T)
    toward=(v[:,0,None]*heading[:,1]-v[:,1,None]*heading[:,0])*np.sign(lateral)
    # Contrast observed velocity with two moving reference directions. Unknown peer heading is masked.
    front=(2.+robot_speed[:,None])*heading-dx
    delta=norm(front)
    aligned=(front*v[:,None]).sum(-1)/np.maximum(.25,delta)
    aligned*=known
    score=known*np.exp(-.5*((along-2.2)**2/1.6**2+lateral**2/1.35**2))
    ids=np.arange(len(x)),dist.argmin(1)
    j=ids[1]
    return np.column_stack([norm(v),dist[ids],robot_speed[j],radial[ids],approach[ids],known[j],
         along[ids],np.abs(lateral[ids]),ahead[ids],toward[ids],aligned[ids],score.max(1),
         (score*(aligned+radial)).max(1),np.abs(norm(v)-.60),np.abs(norm(v)-.45),
         (score*(1.-np.minimum(1.,np.abs(ahead-robot_speed)/.45))).max(1)])

def evidence_probs(features,prior,weights):
    z=np.clip((features-weights['mu'])/weights['std'],-4,4)
    logits=np.mean([np.tanh(z@a+b)@c+d for a,b,c,d in zip(*(weights[k] for k in 'abcd'))],axis=0)
    return softmax(.82*logits+.18*np.log(np.maximum(1e-5,prior)),axis=1)

class InteractionEstimator(LongEstimator):
    def __init__(self,model=MODEL):
        super().__init__()
        self.head=None
        if model is not None:
            with np.load(model/'posterior.npz',allow_pickle=False) as f:self.head=dict(f)

    def reset(self):
        super().reset()
        self.history={}
        self.causal={}
        self.output={}

    def update(self,t,tracks,robot_xy,robot_yaw,robot_vel,robot_ids=None):
        last=self.last
        prior=super().update(t,tracks,robot_xy,robot_yaw,robot_vel,robot_ids)
        self.history={i:h for i,h in self.history.items() if i in tracks}
        self.prior=prior
        self.causal={}
        obs=[i for i in tracks if self.provenance[i]=='measurement']
        result={i:np.asarray(p) for i,p in prior.items()}
        if obs:
            x,v=[np.stack([getattr(tracks[i],field) for i in obs]) for field in ('xy','vel')]
            geo=interaction_features(x,v,np.asarray(robot_xy),np.asarray(robot_yaw),np.asarray(robot_vel))
            for i,g in zip(obs,geo):
                h=self.history.setdefault(i,deque(maxlen=75))
                if h and t-h[-1][0]>.65:h.clear()
                cur=np.r_[g,prior[i],self.adaptive[i],self.filtered[i]]
                h.append((t,cur))
                stamps=np.fromiter((entry[0] for entry in h),float)
                take=np.maximum(0,stamps.searchsorted(t-np.array(LAGS)+1e-6,side='right')-1)
                lagged=np.stack([h[k][1] for k in take])
                self.causal[i]=np.r_[lagged.ravel(),self.features[i],np.maximum(0,t-stamps[take])]
            if self.head is not None:
                probs=evidence_probs(np.stack([self.causal[i] for i in obs]),np.stack([prior[i] for i in obs]),self.head)
                result.update(zip(obs,probs))
        if self.head is not None and last is not None:
            for i,p in prior.items():
                if i not in self.causal and i in self.output:
                    steps=max(0.,(t-last)*10);k=int(steps)
                    transition=self.v5.w['transition']
                    v=self.output[i]@np.linalg.matrix_power(transition,k)
                    result[i]=.96*((1-steps+k)*v+(steps-k)*(v@transition))+.04*self.v5.w['init']
        self.output={i:p/p.sum() for i,p in result.items()}
        return {i:p.tolist() for i,p in self.output.items()}
