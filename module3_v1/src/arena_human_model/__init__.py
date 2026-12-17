"""Pedestrian mode labels shared by the online observer and trajectory predictor."""
from numbers import Integral

MODES = ("REGULAR", "IMPASSIVE", "SURPRISED", "CURIOUS", "SCARED", "THREATENING")
MODES_5 = ("Pass", "Surprised", "Curious", "Scared", "Threatening")
MODE_6_TO_5 = {
    "REGULAR": "Pass",
    "IMPASSIVE": "Pass",
    "SURPRISED": "Surprised",
    "CURIOUS": "Curious",
    "SCARED": "Scared",
    "THREATENING": "Threatening",
}
MODE_6_INDEX_TO_5 = (0, 0, 1, 2, 3, 4)


def canonical_mode(profile, mode):
    if profile == "impassive_static":
        return "IMPASSIVE"
    if profile == "immune_dynamic":
        return "REGULAR"
    if mode not in MODES:
        raise ValueError("unknown simulator mode: " + str(mode))
    return mode


def to_mode_5(mode):
    """Map legacy 6-mode names, 5-mode names, or 6-mode integer indices to MODES_5."""
    if isinstance(mode, Integral):
        if 0 <= mode < len(MODE_6_INDEX_TO_5):
            return MODES_5[MODE_6_INDEX_TO_5[mode]]
        raise ValueError("unknown simulator mode index: " + str(mode))
    if mode in MODES_5:
        return mode
    upper = str(mode).upper()
    if upper in MODE_6_TO_5:
        return MODE_6_TO_5[upper]
    for name in MODES_5:
        if name.upper() == upper:
            return name
    raise ValueError("unknown mode for 5-mode mapping: " + str(mode))


def canonical_mode_5(profile, mode):
    return MODE_6_TO_5[canonical_mode(profile, mode)]
