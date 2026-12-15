"""Causal LiDAR-only inference. The same transform runs in training and ROS."""
from collections import deque
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from .sensor_mode_v4 import OnlineSensorFiveModeV4,calibrated_readout
from ..io import ROOT

WEIGHTS=ROOT/'models/improved/sensor_mode_v5.npz'

class Velocity:
    """History of measured Kalman positions only. No differencing across a gap."""
    def __init__(self,method='adaptive'):
        self.hist={}
        self.method=method

    def apply(self,t,tracks):
        self.hist={i:h for i,h in self.hist.items() if i in tracks}
        for i,tr in tracks.items():
            h=self.hist.setdefault(i,deque(maxlen=5))
            if not tr.measured_this_tick or (h and not .025<t-h[-1][0]<.16):
                h.clear()
            if not tr.measured_this_tick:
                continue
            h.append((t,tr.xy.copy()))
            if len(h)<3 or self.method=='kf': continue
            dt=t-h[-2][0]
            diff=(tr.xy-h[-2][1])/dt
            times=np.array([x[0]-t for x in h])
            w=np.exp(6*times)
            z=times-(w@times)/w.sum()
            ls=((z*w)@np.array([x[1] for x in h]))/(w@z**2)
            if self.method=='diff': v=diff
            elif self.method=='wls': v=ls
            else:
                # React to coherent deceleration; don't turn stationary jitter into motion.
                brake=np.clip((tr.speed-np.linalg.norm(diff))/.22,0.,1.)
                v=.6*tr.vel+.4*ls
                v+=.65*brake*(diff-v)
                if tr.speed<.09 and np.linalg.norm(ls)<.09:
                    v*=.55
            tr.vel=v/max(1.,np.linalg.norm(v)/1.8)
            tr.speed=float(np.linalg.norm(tr.vel))
            if tr.speed<.15: tr.turn_rate=0.

class OnlineSensorFiveModeV5(OnlineSensorFiveModeV4):
    corrected=True
    def reset(self):
        super().reset()
        self.features={}
        self.previous={}
        self.provenance={}
        self.ambiguous={}

    @classmethod
    def load(cls,engineering=False,path=WEIGHTS):
        obj=cls.from_file()
        obj.head=None
        obj.transfer=None
        obj.w["init"]=np.array([.75,.05,.10,.06,.04])
        if not engineering:
            transfer=Path(path).with_name("transfer.json")
            if transfer.exists():obj.transfer=np.asarray(json.loads(transfer.read_text())["coef"])
            with np.load(path,allow_pickle=False) as data: obj.head=dict(data)
        return obj

    def update(self,stamp_s,tracks,robot_xy,robot_yaw,robot_vel,robot_ids=None):
        self.raw_pair={}
        last=self._stamp
        raw=super().update(stamp_s,tracks,robot_xy,robot_yaw,robot_vel,robot_ids)
        dt=.1 if last is None or not 0<stamp_s-last<=1.2 else stamp_s-last
        self.features={};self.provenance={};self.ambiguous={}
        self.previous={i:p for i,p in self.previous.items() if i in tracks}
        result={}
        for i,tr in tracks.items():
            measured=tr.measured_this_tick
            q=np.array(raw[i]) if i in raw else calibrated_readout(self._belief[i], self.readout_temperature)
            self.provenance[i]='measurement' if i in raw else ('propagated' if i in self.previous else 'prior')
            # Inadequate translational evidence is not a new class.
            self.ambiguous[i]=bool(not measured or (tr.speed<.14 and self._sustained_speed[i]<.24) or self._streak[i]<2)
            if i in raw:
                recent=np.stack(list(self._feat_hist[i]))
                epoch=np.asarray(self._times[i])
                ix=np.maximum(0,np.searchsorted(epoch,stamp_s-np.array([0.,.4,1.2,2.5])+1e-6,side='right')-1)
                self.features[i]=np.r_[recent[ix].flatten(),np.log(np.maximum(q,1e-6)),tr.pos_std]
            elif i in self.previous:
                # CTMC prediction without re-observing extrapolated positions.
                pred=self.previous[i]@np.linalg.matrix_power(self.w['transition'],max(1,round(dt/.1)))
                q=.85*pred+.15*q
            result[i]=q
        if self.features and self.head is not None:
            w=self.head
            z=(np.stack(list(self.features.values()))-w['mu'])/w['scale']
            h=np.tanh(np.clip(z,-5,5)@w['a']+w['b'])
            logits=h@w['c']+w['d']
            scores=softmax(logits/w['temp'],axis=1)
            for i,prob in zip(self.features,scores):
                self.raw_pair[i]=(result[i],prob)
                x=self.transfer
                if x is None:
                    result[i]=(1-w['mix'])*result[i]+w['mix']*prob
                else:
                    a,b=np.log(np.maximum(self.raw_pair[i],.001))
                    result[i]=softmax(a*x[:5]+b*x[5:10]+x[10:])
        for i,q in result.items():
            q=np.maximum(q,1e-8)
            result[i]=q/q.sum()
        self.previous=result
        return {i:q.tolist() for i,q in result.items()}
