"""Additional long-interaction candidate. No simulator state, absolute coordinates or scene identifiers."""
import numpy as np
from scipy.special import softmax
from .sensor_mode_v5 import OnlineSensorFiveModeV5,Velocity
from .online_sde import norm
from ..io import ROOT
MODEL=ROOT/'models/long_nav2'

class LongEstimator:
    """Compute the original motion features from KF velocities and run the adaptive branch separately."""
    def __init__(self,model=MODEL):
        self.kf=OnlineSensorFiveModeV5.load(engineering=True)
        self.v5=OnlineSensorFiveModeV5.load()
        self.coef=np.load(model/'fusion.npy',allow_pickle=False) if model is not None else None
        self.reset()

    def reset(self):
        self.kf.reset()
        self.v5.reset()
        self.velocity=Velocity()
        self.previous={};self.last=None
        self.ambiguous={};self.provenance={}

    def update(self,t,tracks,robot_xy,robot_yaw,robot_vel,robot_ids=None):
        if self.last is not None and (t<self.last or t-self.last>1.2):self.reset()
        dt=t-self.last if self.last is not None else .1
        self.last=t
        args=robot_xy,robot_yaw,robot_vel,robot_ids
        self.filtered=self.kf.update(t,tracks,*args)
        self.velocity.apply(t,tracks)
        self.adaptive=self.v5.update(t,tracks,*args)
        self.provenance=self.v5.provenance.copy()
        self.ambiguous=self.v5.ambiguous.copy()
        self.features={}
        beliefs={}
        for i,tr in tracks.items():
            p=np.asarray(self.adaptive[i])
            if self.provenance[i]=='measurement':
                kf=np.asarray(self.filtered[i])
                eng,head=self.v5.raw_pair[i]
                # Invariant interactions with the closest robot. No heading is
                # obtained from the person, even for ambiguous stopped tracks.
                delta=tr.xy-np.asarray(robot_xy)
                dist=norm(delta);j=int(dist.argmin())
                along=delta[j]/max(.05,dist[j])
                radial=tr.vel@along
                closing=np.asarray(robot_vel)[j]@along-radial
                evidence=np.array([tr.speed,radial,closing,max(0,1-dist[j]/8),
                    min(1.,self.v5._stop_dur[i]),self.v5._sustained_speed[i],min(1.,tr.pos_std*4)])
                feat=np.r_[np.log(np.maximum(np.r_[kf,eng,head],.001)),evidence,1.]
                self.features[i]=feat
                if self.coef is not None:
                    p=softmax(feat@self.coef)
            elif i in self.previous:
                transition=self.v5.w['transition']
                steps=max(0.,dt*10);lo=int(steps);fraction=steps-lo
                prior=self.previous[i]@np.linalg.matrix_power(transition,lo)
                p=(1.-fraction)*prior+fraction*(prior@transition)
                # Uncertainty grows when a target has no new supporting returns.
                p=.97*p+.03*self.v5.w['init']
            p=np.maximum(p,1e-7)
            beliefs[i]=p/p.sum()
        self.previous=beliefs
        return {i:q.tolist() for i,q in beliefs.items()}

# Offline development ablation only. The v6 observer uses the frozen v5 forecast unchanged.
def motion_features(x,v,turn,q,sd):
    speed=norm(v)
    moving=speed>=.10
    ex=v/np.maximum(speed[:,None],.1)
    ex[~moving]=0.
    ey=np.stack([-ex[:,1],ex[:,0]],1)
    rate=np.clip(turn,-1.2,1.2)
    # Orientation-free at rest and equivariant under reflection.
    X=np.column_stack([speed,speed**2,speed*abs(rate),speed*np.minimum(sd,.3),speed[:,None]*q])
    return ex,ey,X,rate[:,None]*X

def correct(x,v,turn,q,sd,pred,coef):
    ex,ey,u,w=motion_features(x,v,turn,q,sd)
    offset=ex[:,None]*(u@coef[0])[...,None]+ey[:,None]*(w@coef[1])[...,None]
    limit=np.linspace(.025,.50,20)
    return pred+offset/np.maximum(1,norm(offset)/limit)[...,None]
