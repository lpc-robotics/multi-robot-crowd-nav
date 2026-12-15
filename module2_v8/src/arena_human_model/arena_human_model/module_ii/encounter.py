"""Causal interaction features, measured positions only. No global scene coordinates in the head."""
from collections import deque

import numpy as np
from scipy.special import softmax

from .interaction import InteractionEstimator
from .online_sde import norm
from ..io import ROOT

MODEL = ROOT/'models/v8'
LAGS = np.array([0., .3, .7, 1.4, 2.7])
MAX_GAP = .65


def relative_evidence(x, v, drive, r, yaw, u):
    """All axes come from observed motion or known robot yaw.

    In the absence of a trustworthy heading, quantities that require it are
    masked. A person has no implicit body direction. The last dimension
    represents features for each track/robot pair.
    """
    speed = norm(u)
    moving = speed >= .10
    known = moving | np.isfinite(yaw)
    heading = np.column_stack((np.cos(yaw), np.sin(yaw)))
    heading[~known] = 0.
    heading[moving] = u[moving]/speed[moving, None]
    perp = np.stack((-heading[:, 1], heading[:, 0]), axis=1)
    rel = x[:, None, :] - r
    dist = norm(rel)
    d = np.maximum(.10, dist)
    dx = (rel*heading).sum(-1)
    dy = (rel*perp).sum(-1)
    lat = np.abs(dy)
    side = np.sign(dy)
    longitudinal = v @ heading.T
    lateral = (v @ perp.T) * side
    rad = (rel * v[:, None]).sum(-1) / d
    closing = (rel * u).sum(-1) / d - rad
    fwd = 1.55 + .75*speed
    front = fwd[:, None]*heading-rel
    fd = norm(front)
    unit = front / np.maximum(.25, fd[..., None])
    align = (v[:, None]*unit).sum(-1)
    intent = (drive[:, None]*unit).sum(-1)
    direct = -(drive[:, None]*rel).sum(-1) / d
    # Sideways interception and backing off from the travel axis are distinct
    # from merely approaching the robot. These scores are translation-free.
    frontness = np.exp(-.5*((dx-fwd)/1.45)**2 - .5*(dy/.8)**2)*known
    close = np.exp(-.5*(d/3.2)**2)
    follow = frontness * np.exp(-np.abs(longitudinal-speed)/.35)
    intercept = (align + rad) * moving * close
    turnaway = np.maximum(0., lateral) * close
    point = np.stack([np.minimum(dist, 9.), rad, closing, direct, dx, lat, longitudinal,
                      lateral, (drive @ perp.T)*side, drive @ heading.T, (fd-dist)*known,
                      align*known, intent*known, (intent-direct)*known, frontness, follow,
                      intercept, turnaway, np.broadcast_to(speed, dist.shape),
                      np.broadcast_to(known, dist.shape)], axis=-1)
    # A softer importance score prevents discontinuous nearest-neighbour switches.
    attention = softmax(-dist + 1.8*frontness + .5*intercept, axis=1)
    pair = (attention[..., None]*point).sum(1)
    pooled = np.column_stack([np.max(e, 1) for e in
        [frontness, follow, intercept, turnaway, close*closing, (intent-direct)*moving*close]])
    return np.column_stack([pair, pooled, 1.-attention.max(1)]), attention


def forward(x, w):
    """Two tanh layers, stacked over independently seeded ensemble members."""
    z = np.clip((x[:, w['columns']]-w['mu'])/w['scale'], -4., 4.)
    outputs = []
    for a, b, c, d, e, f in zip(*(w[k] for k in 'abcdef')):
        outputs.append(np.tanh(np.tanh(z@a+b)@c+d)@e+f)
    return np.mean(outputs, axis=0)


def probabilities(logits, prior, temperature, mix, bias):
    adjusted = (logits+bias)/temperature
    return softmax((1.-mix)*adjusted + mix*np.log(np.maximum(1.e-6, prior)), axis=-1)


class EncounterEstimator(InteractionEstimator):
    """Fixed v5/v6 evidence plus history of alignment, braking and yielding.

    The v7 readout is deliberately disabled. Collection and online inference
    use the exact same code. The identifiers are keys for causal memories only.
    """
    def __init__(self, model=MODEL):
        super().__init__(model=None)
        self.weights = None
        if model is not None:
            with np.load(model/'posterior.npz', allow_pickle=False) as f:
                self.weights = {key: f[key] for key in f.files}

    def reset(self):
        super().reset()
        self.motion = {}
        self.v8_features = {}
        self.posterior = {}
        self.base_dim = None

    def update(self, t, tracks, robot_xy, robot_yaw, robot_vel, robot_ids=None):
        prev = self.last
        priors = super().update(t, tracks, robot_xy, robot_yaw, robot_vel, robot_ids)
        self.motion = {i: seq for i, seq in self.motion.items() if i in tracks and t-seq[-1][0] <= MAX_GAP}
        self.v8_features = {}
        out = {i: np.asarray(p) for i, p in priors.items()}
        ids = list(self.causal)
        if ids:
            names = list(range(len(robot_xy))) if robot_ids is None else list(robot_ids)
            x, v = [np.stack([getattr(tracks[i], key) for i in ids]) for key in ('xy', 'vel')]
            drive = v.copy()
            for a, i in enumerate(ids):
                if i in self.motion:
                    seq = self.motion[i]
                    # Local acceleration from measured velocities only.
                    tau, before = seq[-min(3, len(seq))][:2]
                    if t-tau > .04:
                        drive[a] += .36*(v[a]-before)/(t-tau)
            drive /= np.maximum(1., norm(drive)/2.3)[:, None]
            geo, attention = relative_evidence(x, v, drive, np.asarray(robot_xy),
                                               np.asarray(robot_yaw, float), np.asarray(robot_vel))
            for a, i in enumerate(ids):
                seq = self.motion.setdefault(i, deque(maxlen=54))
                assn = dict(zip(names, attention[a]))
                switch = 0. if not seq else 1.-sum(min(val, seq[-1][2].get(k, 0.)) for k, val in assn.items())
                moving = norm(v[a])
                change = moving - norm(seq[-1][1]) if seq else 0.
                current = np.r_[geo[a], moving, norm(drive[a]), change, switch,
                                abs(tracks[i].turn_rate), min(.5, tracks[i].pos_std)]
                seq.append((t, v[a].copy(), assn, current))
                times = np.fromiter((p[0] for p in seq), float)
                loc = np.maximum(0, times.searchsorted(t-LAGS+1.e-6, side='right')-1)
                sampled = np.stack([seq[idx][3] for idx in loc])
                # Integrate measured evidence with actual timestamps. Missing
                # returns cannot accrue a full interval of front occupancy.
                values = np.stack([e[3] for e in seq])
                weights = np.minimum(.15, np.diff(times, prepend=times[0]-.1))
                window = np.exp((times[None, :]-t)/np.array([[.45], [1.9]]))*weights
                avg = (window @ values)/np.maximum(.01, window.sum(1, keepdims=True))
                self.base_dim = len(self.causal[i])
                self.v8_features[i] = np.r_[self.causal[i], sampled.ravel(), avg.ravel(),
                                            t-times[loc], window.sum(1)]
            if self.weights is not None:
                w = self.weights
                inputs = np.stack([self.v8_features[i] for i in ids])
                post = probabilities(forward(inputs, w), np.stack([out[i] for i in ids]),
                                     w['temperature'], w['mix'], w['bias'])
                out.update(zip(ids, post))
        if prev is not None and 0 <= t-prev <= 1.2:
            steps = 10*(t-prev)
            lo = int(steps)
            trans = self.v5.w['transition']
            for i in out:
                if i not in self.v8_features and i in self.posterior:
                    old = self.posterior[i] @ np.linalg.matrix_power(trans, lo)
                    pred = (1-steps+lo)*old + (steps-lo)*(old@trans)
                    keep = np.exp(-.4*(t-prev))
                    out[i] = keep*pred + (1.-keep)*self.v5.w['init']
        self.posterior = {i: p/p.sum() for i, p in out.items()}
        return {i: p.tolist() for i, p in self.posterior.items()}
