"""Backward-compatible re-export of the shared MDP terms.

The implementations moved to :mod:`src.tasks.common.mdp` so the ``duet`` task
package can share the same term classes (see that package's docstring). This
module keeps every pre-existing ``src.tasks.loco_manip.mdp`` import working --
including ``duet_eval.py``'s ``isinstance`` checks, which only pass because
both packages now resolve to one class object rather than two.
"""

from src.tasks.common.mdp import *  # noqa: F401, F403
