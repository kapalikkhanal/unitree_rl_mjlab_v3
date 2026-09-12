"""Explicit, evaluation-gated stages. All stages share the 71 -> 13 interface.

Stage budgets are additional PPO iterations, not automatic promotion criteria.
Resume the selected previous-stage checkpoint; never restart weights between stages.
"""

from dataclasses import fields
from mjlab.tasks.registry import register_mjlab_task
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from src.tasks.common.mdp.rewards import feet_drag
from mjlab.terrains import (
  TerrainGeneratorCfg, BoxFlatTerrainCfg, HfPyramidSlopedTerrainCfg,
  HfRandomUniformTerrainCfg,
)
from src.tasks.common.mdp.commands import HeightAwareVelocityCommandCfg
from src.tasks.common.mdp.curriculums import terrain_levels_vel

from src.tasks.duet.rl import DuetOnPolicyRunner
from .env_cfgs import unitree_g1_23dof_duet_flat_env_cfg, _arm_pose
from .rl_cfg import unitree_g1_23dof_duet_ppo_runner_cfg


STANDING_HEIGHT = 0.75


def stability_env_cfg(stage: int, play: bool = False, rough: bool = False):
  if stage not in (1, 2, 3, 4):
    raise ValueError("stage must be 1..4")
  cfg = unitree_g1_23dof_duet_flat_env_cfg(
    play=play, arm_mode="off" if stage == 1 else "anchored",
    height_mode="fixed" if stage <= 2 else "command",
    command_curriculum=False,
  )
  cfg.curriculum = {}  # Distributions belong to named stages, not global counters.
  if rough:
    # Blind rough-terrain policy: keep BOTH observation groups identical to flat
    # so checkpoints/normalizers transfer without adding a deploy-only sensor.
    terrain = cfg.scene.terrain
    assert terrain is not None
    terrain.terrain_type = "generator"
    terrain.max_init_terrain_level = 0
    terrain.terrain_generator = TerrainGeneratorCfg(
      size=(8.0, 8.0), border_width=10.0, num_rows=5, num_cols=10,
      curriculum=not play,
      sub_terrains={
        "flat": BoxFlatTerrainCfg(proportion=0.5),
        "slope": HfPyramidSlopedTerrainCfg(
          proportion=0.2, slope_range=(0.0, 0.10),
          platform_width=3.0, border_width=0.25,
        ),
        "slope_inv": HfPyramidSlopedTerrainCfg(
          proportion=0.2, slope_range=(0.0, 0.10), inverted=True,
          platform_width=3.0, border_width=0.25,
        ),
        "uneven": HfRandomUniformTerrainCfg(
          proportion=0.1, noise_range=(0.0, 0.02), noise_step=0.005,
          border_width=0.25,
        ),
      },
    )
    cfg.sim.njmax = 1500
    cfg.sim.mujoco.ccd_iterations = 500
    cfg.sim.contact_sensor_maxmatch = 500
    if not play:
      cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
        func=terrain_levels_vel, params={"command_name": "twist"},
      )
  cfg.episode_length_s = 20.0
  old_twist = cfg.commands["twist"]
  twist = HeightAwareVelocityCommandCfg(**{
    f.name: getattr(old_twist, f.name) for f in fields(old_twist)
  })
  cfg.commands["twist"] = twist
  twist.heading_command = False  # Same yaw-rate command semantics as the joystick.
  twist.ranges.heading = None
  twist.rel_standing_envs = 0.35 if stage < 3 else 0.50
  twist.resampling_time_range = (6.0, 10.0)
  twist.ranges.lin_vel_x = (-0.3, 0.6)
  twist.ranges.lin_vel_y = (-0.25, 0.25)
  twist.ranges.ang_vel_z = (-0.5, 0.5)

  height = cfg.commands["base_height"]
  floor = (STANDING_HEIGHT, STANDING_HEIGHT, 0.45, 0.25)[stage - 1]
  height.height_range = (floor, STANDING_HEIGHT)
  height.floor_curriculum_start = floor
  height.walk_min_height = STANDING_HEIGHT if stage <= 2 else 0.60
  height.max_height_speed = 0.40  # Existing deployment command ramp.
  height.nominal_probability = 0.50
  height.resampling_time_range = (6.0, 10.0)

  arms = cfg.actions["upper_body_pose"]
  arms.init_ratio = 1.0
  arms.resample_steps = 400  # 8 s: reach, then hold instead of reversing every second.
  arms.max_target_speed = 0.7
  arms.walking_motion_scale = 1.0
  arms.sample_range_scale = 0.35
  arms.task_pose_prob = 0.95
  # Include the EXACT gamepad presets; repeat rest to retain default-arm practice.
  rest = _arm_pose(0.35, 0.18, 0.0, 0.87)
  arms.task_poses = (
    rest, rest, rest,
    _arm_pose(-1.35, 0.50, 0.0, 0.87),
    _arm_pose(-1.25, 0.00, 0.0, 0.70),
    _arm_pose(-0.50, 0.12, 0.0, 1.00),
    _arm_pose(-0.90, 0.10, 0.0, 0.30),
    _arm_pose(0.60, 0.15, 0.0, 0.15),
  )
  arms.task_pose_noise = 0.10

  cfg.events["hand_payload"].params["ranges"] = (
    (0.25, 0.25) if stage == 1 else (0.25, 0.75) if stage == 2 else (0.25, 1.75)
  )
  cfg.events["torso_payload"].params["ranges"] = (-0.25, 0.5)
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.02, 0.02), 1: (-0.015, 0.015), 2: (-0.015, 0.015),
  }
  cfg.events["foot_friction"].params["ranges"] = (0.6, 1.2)
  if stage == 1:
    cfg.events.pop("push_robot", None)
    cfg.events.pop("hand_com", None)
  elif not play:
    push = cfg.events["push_robot"]
    push.interval_range_s = (8.0, 12.0)
    push.params["velocity_range"] = {
      "x": (-0.2, 0.2), "y": (-0.2, 0.2), "yaw": (-0.2, 0.2),
    }

  # Initial tuning hypotheses: damp torso motion and action jitter, while allowing
  # ankle balance corrections and avoiding a dominant unobserved position anchor.
  cfg.rewards["body_ang_vel"].weight = -0.15
  cfg.rewards["track_base_height"].weight = 3.0
  cfg.rewards["action_rate_l2"].weight = -0.15
  cfg.rewards["idle_base_motion"].weight = -2.0
  cfg.rewards["idle_position_anchor"].weight = -1.0
  # Restore the original 10 cm target for loose-litter foot clearance.
  cfg.rewards["foot_clearance"].params["target_height"] = 0.10
  cfg.rewards["foot_clearance"].params["relative_to_lower_foot"] = rough
  cfg.rewards["feet_drag"] = RewardTermCfg(
    func=feet_drag, weight=-1.0,
    params={
      "sensor_name": "feet_ground_contact", "z_threshold": 0.07,
      "command_name": "twist", "command_threshold": 0.1,
      "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
      "relative_to_lower_foot": rough,
    },
  )
  for regime in ("std_standing", "std_squatting"):
    cfg.rewards["pose"].params[regime][r".*ankle_roll.*"] = 0.10
    cfg.rewards["pose"].params[regime][r".*hip_roll.*"] = 0.10
  return cfg


for stage, label, budget in (
  (1, "Walk", 10_000), (2, "Carry", 8_000),
  (3, "Height", 10_000), (4, "Deep", 12_000),
):
  runner = unitree_g1_23dof_duet_ppo_runner_cfg(
    max_iterations=budget,
    experiment_name="DUET_G1_23dof_stability",
    entropy_schedule={"high": 0.008, "low": 0.003, "hold_iters": 1000, "decay_iters": 7000},
  )
  runner.algorithm.learning_rate = 3e-4
  runner.actor.distribution_cfg["init_std"] = 0.5
  register_mjlab_task(
    task_id=f"Unitree-G1-23Dof-Duet-Stability-{label}",
    env_cfg=stability_env_cfg(stage), play_env_cfg=stability_env_cfg(stage, play=True),
    rl_cfg=runner, runner_cls=DuetOnPolicyRunner,
  )
  # Same experiment root permits explicit --load-run from a flat checkpoint.
  # Use a distinct --agent.run-name to distinguish flat and rough runs.
  register_mjlab_task(
    task_id=f"Unitree-G1-23Dof-Duet-Stability-Rough-{label}",
    env_cfg=stability_env_cfg(stage, rough=True),
    play_env_cfg=stability_env_cfg(stage, play=True, rough=True),
    rl_cfg=runner, runner_cls=DuetOnPolicyRunner,
  )
