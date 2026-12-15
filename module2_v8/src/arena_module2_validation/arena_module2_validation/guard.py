"""Two-second screening decisions in a fixed ego frame. No clearance guarantees."""
import numpy as np
from .field import box_ahead,box_mass,free_gap,COST
from .entry import in_box

BOX=box_ahead((0.,0.))
def guarded_gap(x,rad):
    l,h,b,t=BOX
    dx=np.maximum(0,np.maximum(l-x[:,0],x[:,0]-h))
    radius=.75+rad
    active=dx<radius
    y=x[active,1];half=np.sqrt(radius[active]**2-dx[active]**2)
    intervals=sorted(zip(np.clip(y-half,b,t),np.clip(y+half,b,t)))
    best=0.;last=b
    for begin,end in intervals+[(t,t)]:
        best=max(best,begin-last);last=max(last,end)
    return float(best)

def screen(x,path,radius,prob):
    if not len(x):return dict(status='unavailable')
    if (path.shape!=(len(x),20,2) or prob.shape!=(len(x),5) or radius.shape!=(len(x),20)
        or not all(np.isfinite(a).all() for a in (x,path,radius,prob)) or (radius<=0).any()
        or (prob<0).any() or not np.allclose(prob.sum(1),1.,atol=1e-4)):raise ValueError('invalid forecast')
    prob=prob/prob.sum(1,keepdims=True)
    outside=~in_box(x,BOX)
    near=np.clip(path,[BOX[0],BOX[2]],[BOX[1],BOX[3]])
    distance=np.linalg.norm(path-near,axis=-1)
    margin=float((distance/radius)[outside].min()) if outside.any() else None
    gap,center=free_gap(path[:,-1],BOX)
    entry=bool((in_box(path,BOX).any(1)&outside).any())
    watch=bool(margin is not None and margin<=.5)
    envelope=bool(margin is not None and margin<=1.)
    narrow=guarded_gap(path[:,-1],radius[:,-1]*.5)
    full=guarded_gap(path[:,-1],radius[:,-1])
    mass=box_mass(path,BOX).mean(1)
    return dict(status='observed',entry=entry,watch=watch,envelope=envelope,
                blocked=bool(gap<.7),narrow=narrow<.7,uncertain_gap=full<.7,
                gap_m=float(gap),center_m=float(center),guarded_gap_m=narrow,
                burden=float(mass@prob@COST),count=float(box_mass(path[:,-1],BOX).sum()))
def from_state(state):
    if not state['tracks']:return dict(status='unavailable')
    a=state['odom'][2];c=np.cos(a);s=np.sin(a)
    rot=np.array([[c,-s],[s,c]])
    x,p,rad,q=(np.asarray([t[key] for t in state['tracks']],float) for key in ['xy','forecast_xy','conformal_r90','probs'])
    return screen((x-state['odom'][:2])@rot,(p-state['odom'][:2])@rot,rad,q)
