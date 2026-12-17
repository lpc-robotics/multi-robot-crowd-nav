"""Module I: Dual-tier local perception firewall and 24-byte unicast peer beacon."""
from .perception_firewall import (
    FORBIDDEN_PSYCHOLOGY_KEYS,
    BEACON_SIZE_BYTES,
    PeerBeacon24B,
    LocalObservationFrame,
    LocalPerceptionBridge,
    ObservationHistoryBuffer,
    ray_occluded_by_walls,
)

__all__ = [
    "FORBIDDEN_PSYCHOLOGY_KEYS",
    "BEACON_SIZE_BYTES",
    "PeerBeacon24B",
    "LocalObservationFrame",
    "LocalPerceptionBridge",
    "ObservationHistoryBuffer",
    "ray_occluded_by_walls",
]
