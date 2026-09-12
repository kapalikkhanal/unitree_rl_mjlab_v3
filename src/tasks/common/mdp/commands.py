"""Command terms specific to the loco-manipulation task."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg

if TYPE_CHECKING:
  import viser

  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["BaseHeightCommandCfg", "BaseHeightCommand"]


class HeightAwareVelocityCommand(UniformVelocityCommand):
  """Preserve requested twist while the height term temporarily inhibits walking."""

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self._requested_twist = self.vel_command_b.clone()

  def _resample_command(self, env_ids):
    super()._resample_command(env_ids)
    self._requested_twist[env_ids] = self.vel_command_b[env_ids]

  def _update_command(self):
    self.vel_command_b[:] = self._requested_twist
    super()._update_command()


@dataclass(kw_only=True)
class HeightAwareVelocityCommandCfg(UniformVelocityCommandCfg):
  def build(self, env):
    return HeightAwareVelocityCommand(self, env)


@dataclass(kw_only=True)
class BaseHeightCommandCfg(CommandTermCfg):
  """Command for a target base (pelvis) height above the feet.

  Lets the policy squat to reach low objects while staying balanced. The target
  is an absolute height in meters, sampled uniformly within ``height_range`` and
  held until resampled. In the viewer it can be driven interactively with a
  slider (the sim analog of a gamepad squat/stand control).
  """

  entity_name: str = "robot"
  height_range: tuple[float, float] = (0.20, 0.78)

  enabled: bool = True
  """Ablation switch for HOMIE contribution (b). When False the commanded height
  is pinned at ``height_range[1]`` for every env at all times, i.e. height stops
  being a task variable and the robot only ever stands. The observation slot is
  still emitted (constant), so the 71-D ONNX interface is unchanged and the
  ablated policy remains deployable. Used by ``Duet-Abl-NoHeightCmd``."""

  # Velocity/height decoupling. The robot may WALK at any height in
  # [walk_min_height, top] (comfortable bent-knee band), but a DEEP squat
  # (< walk_min_height) is only commanded while (near) standing still -- it is
  # never asked to walk while deep-folded. Standing-still envs sample the full
  # squat band [floor, top]; moving envs sample the walk band [walk_min, top].
  velocity_command_name: str = "twist"
  velocity_threshold: float = 0.1
  walk_min_height: float = 0.60

  # Squat-depth curriculum: the squat floor starts shallow and deepens to the
  # full height_range[0] over ``floor_curriculum_steps`` policy steps. Essential
  # when the floor is near the kinematic limit (e.g. 0.15 m) -- the policy masters
  # shallow squats first, then progressively deeper ones. Set the start equal to
  # height_range[0] to disable.
  floor_curriculum_start: float = 0.45
  floor_curriculum_steps: int = 100_000
  max_height_speed: float | None = None
  """Optional command slew limit in m/s; reset starts at nominal height."""
  nominal_probability: float = 0.0
  """Retain nominal-height practice when sampling squat and walk targets."""

  def build(self, env: ManagerBasedRlEnv) -> BaseHeightCommand:
    return BaseHeightCommand(self, env)


class BaseHeightCommand(CommandTerm):
  cfg: BaseHeightCommandCfg

  def __init__(self, cfg: BaseHeightCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._height = torch.full((self.num_envs, 1), cfg.height_range[1], device=self.device)
    # Per-env sampled targets: squat (applied while standing) and walk (applied
    # while moving). Both initialized to the standing height.
    self._squat_target = torch.full(
      (self.num_envs, 1), cfg.height_range[1], device=self.device
    )
    self._walk_target = torch.full(
      (self.num_envs, 1), cfg.height_range[1], device=self.device
    )
    # GUI state (set in create_gui, used in compute).
    self._gui_enabled = None
    self._gui_slider = None
    self._gui_get_env_idx: Callable[[], int] | None = None

  @property
  def command(self) -> torch.Tensor:
    return self._height

  @property
  def _step_count(self) -> int:
    """Global policy-step count, read from the environment.

    See the matching property on ``UpperBodyPoseAction``: ``common_step_counter``
    is checkpointed and restored, a term-local counter is not, so keying the
    squat-depth curriculum off the environment is what makes ``--resume``
    continue the ramp instead of restarting it at the shallow floor.
    """
    return int(self._env.common_step_counter)

  @property
  def current_floor(self) -> float:
    """Squat floor at the current training step (ramps start -> height_range[0])."""
    lo = self.cfg.height_range[0]
    start = self.cfg.floor_curriculum_start
    frac = min(1.0, self._step_count / max(self.cfg.floor_curriculum_steps, 1))
    return start + frac * (lo - start)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    hi = self.cfg.height_range[1]
    n = len(env_ids)
    if not self.cfg.enabled:
      self._squat_target[env_ids] = hi
      self._walk_target[env_ids] = hi
      return
    # Standing envs may squat down to the (curriculum) floor.
    self._squat_target[env_ids] = torch.empty(n, 1, device=self.device).uniform_(
      self.current_floor, hi
    )
    # Walking envs use the comfortable bent-knee band [walk_min, top].
    self._walk_target[env_ids] = torch.empty(n, 1, device=self.device).uniform_(
      self.cfg.walk_min_height, hi
    )
    nominal = torch.rand(n, 1, device=self.device) < self.cfg.nominal_probability
    self._squat_target[env_ids] = torch.where(nominal, hi, self._squat_target[env_ids])
    self._walk_target[env_ids] = torch.where(nominal, hi, self._walk_target[env_ids])

  def reset(self, env_ids):
    self._height[env_ids] = self.cfg.height_range[1]
    return super().reset(env_ids)

  def _update_command(self) -> None:
    # Moving -> walk-band height; (near) standing -> squat target (full depth).
    twist = self._env.command_manager.get_command(self.cfg.velocity_command_name)
    target = self._squat_target
    if twist is not None:
      speed = torch.norm(twist[:, :3], dim=1, keepdim=True)
      moving = speed > self.cfg.velocity_threshold
      target = torch.where(moving, self._walk_target, self._squat_target)
    if self.cfg.max_height_speed is None:
      self._height[:] = target
    else:
      step = self.cfg.max_height_speed * self._env.step_dt
      self._height += (target - self._height).clamp(-step, step)
      # Do not request translation/turning during the rise out of a deep squat.
      # The twist generator reconstructs its command on the next policy step.
      if twist is not None:
        twist[self._height[:, 0] < self.cfg.walk_min_height - 1e-5] = 0.0

  def _update_metrics(self) -> None:
    pass

  # GUI: interactive squat/stand control (mirrors the velocity joystick).

  def create_gui(
    self,
    name: str,
    server: "viser.ViserServer",
    get_env_idx: Callable[[], int],
  ) -> None:
    lo, hi = self.cfg.height_range
    with server.gui.add_folder(name.capitalize()):
      enabled = server.gui.add_checkbox("Enable", initial_value=False)
      slider = server.gui.add_slider(
        "height",
        min=lo,
        max=hi,
        step=0.01,
        initial_value=hi,
      )
    self._gui_enabled = enabled
    self._gui_slider = slider
    self._gui_get_env_idx = get_env_idx

  def compute(self, dt: float) -> None:
    super().compute(dt)
    if self._gui_enabled is not None and self._gui_enabled.value:
      assert self._gui_get_env_idx is not None and self._gui_slider is not None
      idx = self._gui_get_env_idx()
      self._height[idx, 0] = self._gui_slider.value
