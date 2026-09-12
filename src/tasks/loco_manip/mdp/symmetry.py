"""Backward-compatible alias for :mod:`src.tasks.common.mdp.symmetry`.

rsl_rl resolves ``data_augmentation_func`` from a dotted string that is dumped
into each run's ``agent.yaml``. Existing checkpoints record
``src.tasks.loco_manip.mdp.symmetry:mirror_g1_obs_actions``, so this module has
to keep resolving for those runs to be resumable.
"""

from src.tasks.common.mdp.symmetry import *  # noqa: F401, F403
from src.tasks.common.mdp.symmetry import (  # noqa: F401
  mirror_g1_obs_actions as mirror_g1_obs_actions,
)
