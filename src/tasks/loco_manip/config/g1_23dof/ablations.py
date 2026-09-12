"""Matched-budget ablations of the G1-23DOF loco-manipulation training recipe.

Each variant differs from the reference in EXACTLY ONE design choice, so the
resulting policies can be compared under a single evaluation protocol. All
variants train on flat terrain with the same seed, the same PPO settings
(entropy coefficient 0.01, as in stage 1 of the main run) and the same budget.

The curriculum schedule is compressed by 2x relative to the main run (ramps
saturate at ~4,000 instead of ~8,000 iterations) so that within the shortened
ablation budget the reference variant still reaches the full task distribution
and then trains on it for a while. Everything else is the v7 configuration.

Variants
--------
Abl-Reference      full recipe (compressed curriculum), the control condition
Abl-UniformArm     arm-goal disturbance is 100% uniform workspace sampling
                   instead of 70% task-pose anchors + 30% uniform
Abl-NoPayload      no hand or torso payload randomization at all
Abl-NoCurriculum   no staged command curriculum: the full velocity range, the
                   full height range and the final walk/stand mixture are
                   sampled from the first iteration
Abl-ResumeEnt01    control for the two-stage entropy schedule: resumes the SAME
                   iteration-9,000 checkpoint as the deployed policy, with the
                   same curricula pinned at their final values, but keeps the
                   entropy coefficient at 0.01 instead of dropping it to 0.004
"""

from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from src.tasks.loco_manip.mdp import BaseHeightCommandCfg, UpperBodyPoseActionCfg
from src.tasks.loco_manip.rl import VelocityOnPolicyRunner

from .env_cfgs import unitree_g1_23dof_flat_env_cfg
from .rl_cfg import unitree_g1_23dof_ppo_runner_cfg

_ITER = 24
_ABL_END = 4000 * _ITER  # compressed curriculum saturation
_ABL_ITERS = 6001
_ABL_EXPERIMENT = "LocoManip_G1_23dof_Ablation"


def _compress_curriculum(cfg: ManagerBasedRlEnvCfg) -> None:
  """Halve every curriculum horizon (8k -> 4k iterations)."""
  arm = cfg.actions["upper_body_pose"]
  assert isinstance(arm, UpperBodyPoseActionCfg)
  arm.ratio_curriculum_steps = _ABL_END
  bh = cfg.commands["base_height"]
  assert isinstance(bh, BaseHeightCommandCfg)
  bh.floor_curriculum_steps = _ABL_END
  if "command_vel" not in cfg.curriculum:  # play mode clears the curriculum
    return
  cfg.curriculum["command_vel"].params["velocity_stages"] = [
    {"step": 0, "lin_vel_x": (-0.5, 1.0), "lin_vel_y": (-0.4, 0.4),
     "ang_vel_z": (-0.8, 0.8)},
    {"step": 3000 * _ITER, "lin_vel_x": (-0.8, 1.2), "lin_vel_y": (-0.5, 0.5),
     "ang_vel_z": (-1.0, 1.0)},
  ]
  cfg.curriculum["command_mix"].params["stages"] = [
    {"step": 0, "rel_standing_envs": 0.20, "walk_min_height": 0.71},
    {"step": 2500 * _ITER, "rel_standing_envs": 0.30, "walk_min_height": 0.66},
    {"step": _ABL_END, "rel_standing_envs": 0.30, "walk_min_height": 0.60},
  ]


def _pin_full_distribution(cfg: ManagerBasedRlEnvCfg) -> None:
  """Drop every ramp and sample the final (hardest) distribution from step 0."""
  arm = cfg.actions["upper_body_pose"]
  assert isinstance(arm, UpperBodyPoseActionCfg)
  arm.init_ratio = 1.0
  bh = cfg.commands["base_height"]
  assert isinstance(bh, BaseHeightCommandCfg)
  bh.floor_curriculum_start = bh.height_range[0]
  bh.walk_min_height = 0.60
  tw = cfg.commands["twist"]
  assert isinstance(tw, UniformVelocityCommandCfg)
  tw.rel_standing_envs = 0.30
  tw.ranges.lin_vel_x = (-0.8, 1.2)
  tw.ranges.lin_vel_y = (-0.5, 0.5)
  tw.ranges.ang_vel_z = (-1.0, 1.0)
  cfg.curriculum.pop("command_vel", None)
  cfg.curriculum.pop("command_mix", None)


def ablation_env_cfg(variant: str, play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_23dof_flat_env_cfg(play=play)

  if variant == "resume_ent01":
    # Same environment the deployed fine-tune ran in: all ramps pinned final.
    _pin_full_distribution(cfg)
    return cfg

  _compress_curriculum(cfg)

  if variant == "reference":
    pass
  elif variant == "uniform_arm":
    arm = cfg.actions["upper_body_pose"]
    assert isinstance(arm, UpperBodyPoseActionCfg)
    arm.task_pose_prob = 0.0
  elif variant == "no_payload":
    cfg.events.pop("hand_payload", None)
    cfg.events.pop("torso_payload", None)
  elif variant == "no_curriculum":
    _pin_full_distribution(cfg)
    # Only the COMMAND staging is removed; the arm-motion ramp is left intact so
    # this variant differs from the reference in exactly one thing.
    arm = cfg.actions["upper_body_pose"]
    assert isinstance(arm, UpperBodyPoseActionCfg)
    arm.init_ratio = 0.0
    arm.ratio_curriculum_steps = _ABL_END
  else:
    raise ValueError(f"Unknown ablation variant: {variant}")

  return cfg


def ablation_ppo_cfg(fresh: bool = True) -> RslRlOnPolicyRunnerCfg:
  cfg = unitree_g1_23dof_ppo_runner_cfg()
  cfg = replace(
    cfg,
    algorithm=replace(cfg.algorithm, entropy_coef=0.01),
    max_iterations=_ABL_ITERS if fresh else 3001,
    save_interval=500,
    experiment_name=_ABL_EXPERIMENT if fresh else "LocoManip_G1_23dof",
  )
  return cfg


_VARIANTS = {
  "Abl-Reference": "reference",
  "Abl-UniformArm": "uniform_arm",
  "Abl-NoPayload": "no_payload",
  "Abl-NoCurriculum": "no_curriculum",
}

for _task_suffix, _variant in _VARIANTS.items():
  register_mjlab_task(
    task_id=f"Unitree-G1-23Dof-LocoManip-{_task_suffix}",
    env_cfg=ablation_env_cfg(_variant),
    play_env_cfg=ablation_env_cfg(_variant, play=True),
    rl_cfg=ablation_ppo_cfg(fresh=True),
    runner_cls=VelocityOnPolicyRunner,
  )

register_mjlab_task(
  task_id="Unitree-G1-23Dof-LocoManip-Abl-ResumeEnt01",
  env_cfg=ablation_env_cfg("resume_ent01"),
  play_env_cfg=ablation_env_cfg("resume_ent01", play=True),
  rl_cfg=ablation_ppo_cfg(fresh=False),
  runner_cls=VelocityOnPolicyRunner,
)
