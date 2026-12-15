"""Review two corridor events from public causal state. This module never issues commands."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from .entry_score import distances
from .guard import BOX, from_state, free_gap, guarded_gap, box_mass, in_box

MODEL = Path(__file__).resolve().parents[3]/'models/v8/review.json'
TIMES = np.arange(1, 21)*.1


def boundary(a):
    x, y = a[..., 0], a[..., 1]
    return np.stack([BOX[0]-x, x-BOX[1], BOX[2]-y, y-BOX[3]], -1)


def describe(state):
    """Keep r90 and scene-specific metadata entirely outside the score.

    Output includes a row per person for entry and one row for terminal
    blockage. All distances use the robot coordinate frame fixed at origin time.
    """
    tracks = state['tracks']
    if not tracks: return None
    origin, yaw = np.asarray(state['odom'][:2]), state['odom'][2]
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    x, v, p, q = (np.asarray([a[k] for a in tracks]) for k in ['xy', 'vel', 'forecast_xy', 'probs'])
    x, v, p = (x-origin)@rot, v@rot, (p-origin)@rot
    if p.shape != (len(x), 20, 2) or q.shape != (len(x), 5):
        raise ValueError('malformed track prediction')
    if not all(np.isfinite(a).all() for a in [x, v, p, q]):
        raise ValueError('invalid state')
    q = q/q.sum(1, keepdims=True)
    age, sd, turn = np.array([[t.get('age_since_update_s', 0.), t['pos_std'], abs(t.get('turn_rate', 0.))]
                              for t in tracks]).T
    cv = x[:, None] + v[:, None]*TIMES[:, None]
    start, d, b = distances(x), distances(p), distances(cv)
    speed = np.linalg.norm(v, axis=1)
    best, straight = d.min(1), b.min(1)
    toward = start-best
    moving = speed+.12
    near = boundary(x)
    edge = near.argmax(1)
    dx = np.stack([v[:, 0], -v[:, 0], v[:, 1], -v[:, 1]], 1)
    normal = dx[np.arange(len(x)), edge]
    endpoint = p[:, -1]
    error = np.linalg.norm(endpoint-cv[:, -1], axis=-1)
    deviation = np.linalg.norm(p-cv, axis=-1)
    # An observation-only scale and CV disagreement are available before
    # independent marginal calibration. Neither requires a learned radius.
    scale = .065 + sd + .40*speed + .25*error + .25*(1.-q.max(1))
    margin = (d/(.055+sd[:, None]+TIMES*(scale[:, None]/2))).min(1)
    entry = np.column_stack([start, np.clip(start, -.10, .1), np.abs(start),
        start>=0., np.minimum(start, 0.), np.partition(near, -2)[:, -2],
        edge<2, edge==0, edge==1, normal, np.abs(normal), normal/moving,
        best, toward, np.abs(best), straight, toward/moving, margin, best/moving,
        np.maximum(0., best)/scale, best-straight, d.argmin(1)*.1, b.argmin(1)*.1,
        d[:, [0, 4, 9, 14, 19]], b[:, [4, 9, 19]], error, deviation.max(1),
        start-d[:, 4], start-d[:, 9], sd, age, speed, turn, q, 1.-q.max(1),
        np.abs(start)/(.04+sd), start/scale])
    width, middle = free_gap(endpoint, BOX)
    wcv, _ = free_gap(cv[:, -1], BOX)
    mass = box_mass(endpoint, BOX)
    candidate = distances(endpoint)
    narrow = [guarded_gap(endpoint, frac*scale) for frac in (.20, .45, .80)]
    recent = [free_gap(p[:, j], BOX)[0] for j in (9, 14, 17)]
    active = np.exp(-np.maximum(candidate, 0.)**2/.8)
    nearby = np.sort(np.abs(candidate))
    width_score = np.array([width, abs(middle), wcv, width-wcv, *narrow, *recent,
        width-recent[1], width-narrow[0], free_gap(x, BOX)[0], mass.sum(), box_mass(cv[:, -1], BOX).sum(),
        np.sum(candidate<.75), np.sum(candidate<.30), active.sum(), active@error,
        active@speed, active@sd, active@age, active@scale, active@turn, *list(active@q),
        nearby[0], np.max(active*scale), np.max(active*error), np.max(active*speed),
        np.sum(np.abs(candidate-.75)<.18), np.sum(active*(1.-q.max(1)))])
    # Analytic reference scores can also be selected without network weights.
    entry_ref = np.maximum(margin, -start/(.045+sd))
    gap_ref = np.asarray([narrow[1]])
    return {'entry': (np.clip(entry, -5., 5.), expit(-entry_ref)),
            'blocked': (np.clip(width_score[None, :], -8., 8.), expit(3*(.7-gap_ref)))}


def predict(features, analytic, config):
    if config['kind'] == 'analytic': return analytic
    z = np.clip((features-config['mu'])/config['scale'], -5., 5.)
    if config['kind'] == 'linear':
        return expit(z@config['coef']+config['intercept'])
    if config['kind'] == 'ensemble':
        logits = [np.tanh(z@a+b)@c+d for a, b, c, d in zip(*(config[k] for k in 'abcd'))]
        return expit(np.mean(logits, axis=0)).ravel()
    raise ValueError(config['kind'])


@lru_cache(maxsize=1)
def load(path=MODEL):
    content = json.loads(path.read_text())
    models = {}
    for key in ('entry', 'blocked'):
        model = content[key]
        models[key] = {k: np.asarray(v) if isinstance(v, list) else v for k, v in model.items()}
        if not np.isfinite(model['threshold']) or not 0. <= model['threshold'] <= 1.:
            raise ValueError('review threshold')
    return models


def review(state, guard=None, models=None):
    if guard is None: guard = from_state(state)
    if guard['status'] == 'unavailable':
        return {'status': 'unavailable'}
    data = describe(state)
    if models is None: models = load()
    flags = dict(guard)
    for label in ('entry', 'blocked'):
        model = models[label]
        score = float(predict(*data[label], model).max())
        if not np.isfinite(score): raise ValueError('invalid risk score')
        flags[label+'_score'] = score
        flags[label+'_review'] = bool(guard[label] or score >= model['threshold'])
    return flags
