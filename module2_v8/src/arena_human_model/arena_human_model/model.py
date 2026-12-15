"""Unified sampled-memory Itô predictor, independent of the simulator backend."""
from dataclasses import dataclass, asdict
import numpy as np
from scipy.special import expit

from . import MODES


@dataclass(frozen=True)
class SharedParameters:
    robot_range: float = 2.0
    front_offset: float = 1.5
    human_strength: float = .5
    human_range: float = .8
    wall_strength: float = .1
    wall_range: float = .5
    exclusion_strength: float = .05
    exclusion_steepness: float = 10.
    exclusion_distance: float = .85

    def validate(self):
        if not all(np.isfinite(v) and v > 0 for v in asdict(self).values()):
            raise ValueError("shared parameters must be positive and finite")


@dataclass(frozen=True)
class ModeParameters:
    beta: float = 1.
    alpha_radial: float = 0.
    alpha_front: float = 0.
    maximum_speed: float = 1.
    diffusion: float = 1e-4

    def validate(self):
        if not all(np.isfinite(v) for v in asdict(self).values()) or self.beta < 0 or self.maximum_speed <= 0 or self.diffusion <= 0:
            raise ValueError("invalid mode parameters")


def clip_speed(velocity, maximum):
    v = np.asarray(velocity, dtype=float)
    norm = np.linalg.norm(v, axis=-1)
    scale = np.minimum(1., np.asarray(maximum)/np.maximum(norm, 1e-15))
    return v*scale[..., None]


def belief_weighted_human_field(position, neighbors, beliefs, strengths, ranges, normalization):
    """Eq. 45 for one own-mode row of the pair-parameter matrices.

    The basic fitter shares strengths/ranges across all mode pairs. Supplying
    distinct six-element rows enables the same equation with neighbor beliefs,
    without changing the integration structure or introducing latent truth.
    """
    valid = np.all(np.isfinite(neighbors), axis=-1)
    beliefs = np.asarray(beliefs, dtype=float)
    if beliefs.shape != (*neighbors.shape[:2], 6) or np.any(beliefs < 0) or not np.all(np.isfinite(beliefs)):
        raise ValueError("invalid neighbor beliefs")
    if np.any(np.abs(beliefs.sum(axis=-1)[valid]-1) > 1e-6):
        raise ValueError("neighbor beliefs must sum to one")
    a = np.asarray(strengths, dtype=float); b = np.asarray(ranges, dtype=float)
    if np.any(a < 0) or np.any(b <= 0):
        raise ValueError("invalid Gaussian pair-potential parameters")
    relative = position[:, None, :]-np.nan_to_num(neighbors)
    d2 = np.sum(relative**2, axis=-1)
    amplitude = np.sum(beliefs*a/(b*b)*np.exp(-d2[..., None]/(2*b*b)), axis=-1)*valid
    return np.sum(amplitude[..., None]*relative, axis=1)/np.asarray(normalization)[:, None]


def interaction_fields(context, parameters):
    """Vectorized batch: position N×2; robot/neighbor positions N×R/P×2.

    Robots with unavailable orientation still contribute radial/body fields.
    Missing map geometry contributes no wall field and must be flagged upstream.
    A/B parameters use drift-potential units, not the acceleration units of SFM.
    """
    parameters.validate()
    p = np.atleast_2d(np.asarray(context["position"], dtype=float))
    n = len(p); zero = np.zeros((n, 2))
    robots = np.asarray(context.get("robots", np.empty((n, 0, 2))), dtype=float)
    valid = np.all(np.isfinite(robots), axis=-1)
    delta = p[:, None, :]-np.nan_to_num(robots)
    distance = np.linalg.norm(delta, axis=-1)
    away = delta/np.maximum(distance[..., None], 1e-9)
    # At exact overlap no radial direction is observed; use zero, never a secret ID.
    weight = np.exp(-distance**2/(2*parameters.robot_range**2))*valid
    radial = np.sum(weight[..., None]*away, axis=1)
    headings = context.get("robot_directions", np.full_like(robots, np.nan))
    heading_valid = np.all(np.isfinite(headings), axis=-1)
    front_points = context.get("front_points")
    if front_points is None:
        front_points = np.nan_to_num(robots)+parameters.front_offset*np.nan_to_num(headings)
    else:
        front_points = np.asarray(front_points, dtype=float)
        if front_points.shape != robots.shape:
            raise ValueError("one planar front point per robot required")
        heading_valid = heading_valid & np.isfinite(front_points).all(axis=-1)
    front_delta = np.nan_to_num(front_points)-p[:, None, :]
    front_norm = np.linalg.norm(front_delta, axis=-1)
    front = np.sum((weight*heading_valid)[..., None]*front_delta/np.maximum(front_norm[..., None], 1e-9), axis=1)
    z = parameters.exclusion_steepness*(parameters.exclusion_distance-distance)
    exclusion_amplitude = parameters.exclusion_strength*parameters.exclusion_steepness*np.logaddexp(0., z)*expit(z)*valid
    body = np.sum(exclusion_amplitude[..., None]*away, axis=1)
    neighbors = np.asarray(context.get("neighbors", np.empty((n, 0, 2))), dtype=float)
    neighbor_valid = np.all(np.isfinite(neighbors), axis=-1)
    relative = p[:, None, :]-np.nan_to_num(neighbors)
    d2 = np.sum(relative**2, axis=-1)
    normalization = np.asarray(context.get("normalization", np.ones(n)))
    if np.any(normalization <= 0):
        raise ValueError("population normalization must be positive")
    if "neighbor_beliefs" in context:
        human = belief_weighted_human_field(p, neighbors, context["neighbor_beliefs"],
            context.get("human_strengths_by_neighbor_mode", np.full(6, parameters.human_strength)),
            context.get("human_ranges_by_neighbor_mode", np.full(6, parameters.human_range)), normalization)
    else:
        human = parameters.human_strength/(parameters.human_range**2)*np.sum(
            np.exp(-d2/(2*parameters.human_range**2))[..., None]*relative*neighbor_valid[..., None], axis=1)/normalization[:, None]
    wall = zero.copy()
    nearest_obstacle_distance = np.full(n, np.inf)
    if "bounds" in context:
        bounds = np.broadcast_to(context["bounds"], (n, 4))
        ds = np.column_stack([p[:, 0]-bounds[:, 0], bounds[:, 1]-p[:, 0], p[:, 1]-bounds[:, 2], bounds[:, 3]-p[:, 1]])
        normals = np.asarray([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
        # Signed boundary distance gives outward-to-free-space response even for
        # a sampled position just outside a known rectangular domain.
        nearest = np.argmin(ds, axis=1)
        nearest_obstacle_distance = ds[np.arange(n), nearest]
        amp = parameters.wall_strength/parameters.wall_range*np.exp(np.clip(-nearest_obstacle_distance/parameters.wall_range, -50, 30))
        wall = amp[:, None]*normals[nearest]
    if "obstacle_segments" in context:
        for start, end in np.asarray(context["obstacle_segments"]):
            d = end-start; ratio = np.clip((p-start)@d/max(d@d, 1e-12), 0, 1)
            normal = p-(start+ratio[:, None]*d)
            dist = np.linalg.norm(normal, axis=1)
            closer = dist < nearest_obstacle_distance
            candidate = (parameters.wall_strength/parameters.wall_range*np.exp(-dist/parameters.wall_range))[:, None]*normal/np.maximum(dist[:, None], 1e-9)
            wall[closer] = candidate[closer]; nearest_obstacle_distance[closer] = dist[closer]
    return dict(radial=radial, front=front, human=human, wall=wall, body=body)


def drift(context, mode_parameters, shared, return_terms=False):
    mode_parameters.validate()
    fields = interaction_fields(context, shared)
    persistence = mode_parameters.beta*np.atleast_2d(context["last_velocity"])
    raw = persistence+mode_parameters.alpha_radial*fields["radial"]+mode_parameters.alpha_front*fields["front"]+fields["human"]+fields["wall"]+fields["body"]
    result = clip_speed(raw, mode_parameters.maximum_speed)
    return (result, dict(fields, persistence=persistence, raw=raw)) if return_terms else result


def gaussian_increment_log_likelihood(displacement, velocity, dt, diffusion):
    dt = np.asarray(dt); diffusion = np.asarray(diffusion)
    if np.any(dt <= 0) or np.any(diffusion <= 0):
        raise ValueError("dt/diffusion must be positive")
    error = np.asarray(displacement)-np.asarray(velocity)*dt[..., None]
    variance = 2*diffusion*dt
    return -np.log(2*np.pi*variance)-np.sum(error**2, axis=-1)/(2*variance)


def stochastic_step(context, mode_parameters, shared, dt, rng):
    if dt <= 0:
        raise ValueError("dt must be positive")
    p = np.atleast_2d(context["position"])
    return p+drift(context, mode_parameters, shared)*dt+np.sqrt(2*mode_parameters.diffusion*dt)*rng.normal(size=p.shape)


def model_document(shared, modes):
    return dict(shared=asdict(shared), modes={k: asdict(v) for k, v in modes.items()},
        units=dict(beta="dimensionless", alpha_radial="m/s", alpha_front="m/s", maximum_speed="m/s", diffusion="m^2/s", potential_strength="m^2/s"),
        recent_velocity="causal 0.5 s regression; fixed over forecast window until next measured update",
        noise="isotropic effective residual position diffusion; sample difference velocities not hard limited")
