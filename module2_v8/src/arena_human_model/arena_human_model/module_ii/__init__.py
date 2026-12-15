"""Module II research pipeline. Artifacts carry explicit evidence/validation levels."""
import os
from pathlib import Path
from ..io import DATA, ROOT

ARTIFACTS = Path(os.environ.get('MODULE_II_ARTIFACTS', str(DATA / 'module_ii/pilot_v4')))
DEFAULT_SDE_BASELINE_PATH = Path(
    os.environ.get(
        'MODULE_II_DEFAULT_SDE',
        str(ROOT / 'models/baseline/ag_r1_action_sde.json'),
    )
)
DEFAULT_SDE_FAMILY = 'ag_r1_action_sde'
