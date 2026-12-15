"""Causal corridor screening score. The frozen centre, half and full envelope flags are retained."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
from scipy.special import expit
from .guard import BOX,from_state
WEIGHTS=Path(__file__).resolve().parents[3]/'models/interaction/entry.json'

def distances(points):
    # Positive outside, negative inside. Project to each of the four directed edges.
    x,y=points[...,0],points[...,1]
    l,h,b,t=BOX
    return np.maximum(np.maximum(l-x,x-h),np.maximum(b-y,y-t))

def descriptors(state):
    tr=state['tracks']
    if not tr:return None
    origin=np.asarray(state['odom'][:2]);yaw=state['odom'][2]
    c,s=np.cos(yaw),np.sin(yaw)
    rot=np.array([[c,-s],[s,c]])
    xy,vel,path,prob=[np.asarray([item[k] for item in tr]) for k in ['xy','vel','forecast_xy','probs']]
    x=(xy-origin)@rot;v=vel@rot;p=(path-origin)@rot
    times=np.arange(1,21)*.1
    start=distances(x);d=distances(p)
    cv=distances(x[:,None]+v[:,None]*times[:,None])
    speed=np.linalg.norm(v,axis=1)
    close=start-d.min(1);sd=np.asarray([a['pos_std'] for a in tr])
    z=np.column_stack([np.clip(start,-.35,2),np.minimum(start,0),start>0.,
        np.abs(start),np.clip(d.min(1),-.6,.8),d.min(1),np.minimum(d.min(1),0),
        d[:,4],d[:,9],d[:,-1],cv.min(1),np.minimum(cv.min(1),0),
        np.minimum(0.,close),close,close/(speed+.18),speed,
        np.minimum(.7,sd),prob,1-prob.max(1),abs(d[:,-1]-cv[:,-1]),
        np.maximum(0,d.min(1))/(speed+.2),np.minimum(.3,np.abs(start))])
    return np.clip(z,-4.,4.)

@lru_cache(maxsize=1)
def load():
    return json.loads(WEIGHTS.read_text())

def scored(state,guard=None):
    if guard is None:guard=from_state(state)
    if guard['status']=='unavailable':return guard
    cfg=load()
    features=descriptors(state)
    score=expit(features@cfg['coef']+cfg['offset'])
    return dict(guard,entry_score=float(score.max()),entry_review=bool(guard['entry'] or score.max()>=cfg['threshold']))
