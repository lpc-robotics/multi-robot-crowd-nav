"""Causal AG-R1 forecaster with shared draws for alternative robot actions."""
import ctypes as C
import json
import numpy as np
from .action_sde import OnlineVectorizedSDE, MODES_5, WORLD_BOUNDS, ou_step_coeffs
from ..io import DATA, ROOT

CAL=ROOT/'models/improved/radius.json'
H=20
T=np.arange(H)*.1
def norm(x): return np.linalg.norm(x,axis=-1)
def unit(theta): return np.stack((np.cos(theta),np.sin(theta)),-1)
def dot(x,y): return (x*y).sum(-1)

def parameter_vector(d):
    lam=max(.05,d['lam'])
    p1,p2,v,pv,p=ou_step_coeffs(lam,.1)
    s=np.sqrt(v)
    qa,qb=np.maximum(1e-10,np.array([d['q_par'],d['q_perp']])*d.get('q_scale',1.)**2)
    return [lam,p1,p2,s,pv/s,np.sqrt(max(0,p-(pv/s)**2)),np.sqrt(qa),np.sqrt(qb),np.sqrt((qa+qb)/2),
            d['beta_v'],d['g_main'],d['d_ref'],d['k_slow'],d.get('g_tail',0.),d.get('sigma_sca',3.2),
            d['a_cpa_r'],d['a_cpa_h'],d['a_body'],d['a_human'],d['a_wall'],0.]

class BatchSDE:
    def __init__(self,path=None,world_bounds=None,calibration=CAL):
        self.base=OnlineVectorizedSDE.from_file(path)
        self.bounds=world_bounds if world_bounds is not None else WORLD_BOUNDS
        self.adjust=json.loads(calibration.read_text()) if calibration and calibration.exists() else {}
        modes=[self.base.sde.modes[name] for name in MODES_5]
        self.params=np.asarray([parameter_vector(d) for d in modes])
        self.turn=np.array([[d['turn_gain'],max(.08,d['turn_tau'])] for d in modes])
        dll=C.CDLL(str(DATA/'lib/sde_batch.so'))
        if dll.sde_batch_kernel_version()!=2: raise RuntimeError('unexpected batch kernel version')
        self.run=dll.rollout_sde_batch_f64
        self.run.argtypes=[C.c_int]*8+[C.c_void_p]*21
        self.run.restype=C.c_int

    def predict_batch_actions(self,xy,v,turn,robot_xy,robot_yaw,robot_vel,actions=None,particles=1,seed=412):
        """Return position and velocity [action,mode,person,particle,time,xy]. NaN peer yaw is unknown."""
        x,v,r,y,u=map(lambda z:np.asarray(z,dtype=float),(xy,v,robot_xy,robot_yaw,robot_vel))
        n=len(x);nr=len(r);b=5*n
        if not n or not nr or x.shape!=v.shape or x.shape!=(n,2) or r.shape!=u.shape or r.shape!=(nr,2) or y.shape!=(nr,) or np.shape(turn)!=(n,):
            raise ValueError('invalid people or robot state')
        if not all(np.isfinite(a).all() for a in [x,v,r,u,turn,y[0]]) or particles<1: raise ValueError('invalid numeric input')
        if actions is None: actions=[(float(dot(u[0],unit(y[0]))),0.)]
        a=np.asarray(actions,float)
        k=len(a)
        if a.shape!=(k,2) or not k or not np.isfinite(a).all(): raise ValueError('expected K controls (m/s, rad/s)')
        m=np.repeat(np.arange(5,dtype=np.int32),n); ids=np.tile(np.arange(n,dtype=np.int32),5)
        prm=self.params[m].copy();prm[:,18]/=np.sqrt(n)
        p=x[ids];vel=v[ids];spd=norm(vel)
        g,tau=self.turn[m].T
        omega=np.where(spd>=.18,np.clip(np.asarray(turn)[ids],-2,2),0)
        angle=np.arctan2(vel[:,1],vel[:,0])+g*omega*tau*(1-np.exp(-T[:,None]/tau))
        cont=unit(angle)*spd[:,None]
        heading=np.nan_to_num(unit(y))
        # No proxy orientation for a stationary pedestrian or a stationary unknown peer.
        dr=r-p[:,None];d=norm(dr)
        dt=dr+((m==4)[:,None]*(prm[:,11,None]+norm(u)))[...,None]*heading
        def cosine(delta):
            return np.where(spd[:,None]>=.18,dot(vel[:,None],delta)/np.maximum(spd[:,None]*norm(delta),1e-6),0.)
        valid=(d<=8)&(cosine(dr)>=-np.sqrt(.5))
        logits=np.where(valid,-d/2.5+1.8*cosine(dt)+1.2*cosine(dr),-1e9)
        weights=np.exp(logits-logits.max(1,keepdims=True))*valid
        weights/=np.maximum(weights.sum(1,keepdims=True),1e-12)
        target=(weights[...,None]*dt).sum(1)
        yields=(spd>.25)&(norm(target)>.5)&(dot(vel,target)<-.15*spd*norm(target))
        gate=np.where(yields,np.clip(prm[:,12],.15,1.),1.)
        dirs=np.broadcast_to(heading,(H,k,nr,2)).copy()
        dirs[:,:,0]=unit(y[0]+T[:,None]*a[:,1])
        rv=np.broadcast_to(u,dirs.shape).copy()
        rv[:,:,0]=a[:,0,None]*dirs[:,:,0]
        rp=np.broadcast_to(r,dirs.shape).copy()
        rp[1:]+=.1*np.cumsum(rv[:-1],axis=0)
        def expand(z):return np.broadcast_to(z[:,:,None],(H,k,b)+z.shape[2:])
        nb=x[None]+T[:,None,None]*v
        noise=np.random.default_rng(seed).normal(size=(H,n,particles,2,2)) if particles>1 else np.zeros((1,))
        paths=np.empty((k,5,n,particles,H,2))
        speeds=np.empty_like(paths)
        args=[m,ids,p,vel/np.maximum(1,spd[:,None]/1.6),vel,cont,np.broadcast_to(self.bounds,(b,4)),prm,gate,
              np.broadcast_to(valid,(k,b,nr)),expand(rp),expand(rv),expand(norm(rv)),expand(dirs),np.broadcast_to(weights,(k,b,nr)),
              ids[:,None]!=np.arange(n),np.broadcast_to(nb[:,None],(H,b,n,2)),np.broadcast_to(v,(b,n,2)),noise,paths,speeds]
        buf=[np.ascontiguousarray(z,np.int32 if i<2 else (np.uint8 if i in (9,15) else np.float64)) for i,z in enumerate(args)]
        rc=self.run(k,b,n,particles,H,nr,n,int(particles==1),*[z.ctypes.data for z in buf])
        if rc:raise RuntimeError(f'SDE error {rc}')
        alpha=self.adjust.get('sde_weight',1.)
        if alpha!=1.:
            cv=x[:,None,None]+v[:,None,None]*(T[:,None]+.1)
            paths=alpha*paths+(1-alpha)*cv
            speeds=alpha*speeds+(1-alpha)*v[:,None,None]
        return paths,speeds

    def radius(self,q,std,speed):
        r=np.hypot(q@self.base._r90_mat,1.65*std[:,None])
        scale=self.adjust.get('scale',[[1.]*H]*2)
        return np.maximum(.035,r*np.asarray(scale)[(speed>=.16).astype(int)])

    def predict_tracks(self,confirmed_tracks,mode_probs,robot_xy,robot_yaw,robot_vel,*,ego_cmd_vw=None):
        keys=sorted(confirmed_tracks)
        if not keys:return {}
        t=[confirmed_tracks[i] for i in keys]
        q=np.array([mode_probs.get(i,[1.,0,0,0,0]) for i in keys],float)
        q/=q.sum(1,keepdims=True)
        args=([a.xy for a in t],[a.vel for a in t],[a.turn_rate for a in t],robot_xy,robot_yaw,robot_vel)
        z,vel=self.predict_batch_actions(*args,actions=None if ego_cmd_vw is None else [ego_cmd_vw])
        pred=np.einsum('mnht,nm->nht',z[0,:,:,0],q)
        mv=np.einsum('mnht,nm->nht',vel[0,:,:,0],q)
        radius=self.radius(q,np.array([a.pos_std for a in t]),np.array([a.speed for a in t]))
        return {i:dict(mean_xy=pred[j].round(4).tolist(),mean_vel=mv[j].round(4).tolist(),r90=radius[j].round(4).tolist()) for j,i in enumerate(keys)}
