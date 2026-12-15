"""Sensor-only corridor entry warnings. Radii are marginal per horizon."""
import numpy as np
from .field import box_ahead


def in_box(points,box):
    lo,hi,b,t=box
    x,y=np.moveaxis(points,-1,0)
    return (x>lo)&(x<hi)&(y>b)&(y<t)


def warnings(state):
    """Return one flag per published track. Empty input indicates unavailable coverage."""
    tracks=state['tracks']
    if not tracks:
        return None
    origin=np.array(state['odom'][:2])
    angle=state['odom'][2]
    c,s=np.cos(angle),np.sin(angle)
    rotation=np.array([[c,-s],[s,c]])
    start=(np.array([p['xy'] for p in tracks])-origin)@rotation
    path=(np.array([p['forecast_xy'] for p in tracks])-origin)@rotation
    radius=np.array([p['conformal_r90'] for p in tracks])
    if (path.shape!=(len(tracks),20,2) or radius.shape!=path.shape[:-1]
            or not all(np.isfinite(a).all() for a in (path,start,radius)) or (radius<0).any()):
        raise ValueError('invalid history or forecast')
    box=box_ahead([0.,0.])
    outside=~in_box(start,box)
    near=np.clip(path,[box[0],box[2]],[box[1],box[3]])
    distance=np.linalg.norm(path-near,axis=2)
    return dict(mean=outside&in_box(path,box).any(axis=1),
                envelope=outside&(distance<=radius).any(axis=1))
