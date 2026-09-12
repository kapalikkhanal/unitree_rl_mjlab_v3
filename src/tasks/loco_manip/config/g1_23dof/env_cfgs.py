"""Unitree G1-23DOF loco-manipulation environment configurations (v7).

v7 is a stability-focused rebuild aligned with proven open-source G1 configs:

- HOMIE / OpenHomie (arXiv:2502.13013) ``g1_29dof_config.py`` -- same
  decoupled lower-body-RL + external-arms architecture as this task.
- mjlab-homierl (github.com/Nagi-ovo/mjlab-homierl) -- HOMIE re-implemented on
  mjlab itself, incl. Dex3 hands welded on as inertial attachments.
- unitree_rl_lab G1-29dof velocity task (IsaacLab).
- NVIDIA GR00T-WholeBodyControl decoupled WBC (RL legs + IK arms on G1).

Key changes vs v6, and why:

1. VELOCITY CAP. The old curriculum expanded lin_vel_x to (-1.0, 2.0) at 5k
   iterations -- right before training started degrading. Every reference
   config caps forward speed at 1.0-1.2 m/s (HOMIE: (-0.8, 1.2)); chasing a
   2 m/s sprint with externally-driven arms + payload destroys the walk/stand
   behaviors this robot actually needs. v7 tops out at (-0.8, 1.2).
2. STAGED COMMAND-DISTRIBUTION CURRICULUM (walk -> squat -> mixed), and all
   curricula stretched to saturate at ~8k iterations instead of ~4.2k, sized
   for a 20k-iteration run.
3. TASK-FOCUSED ARM POSES. 70% of arm goals are now deployment poses (box
   carry at waist/chest, forward reach, low pick with squat, high reach) +
   noise, instead of uniform random motion. 30% stays uniform for robustness.
4. PAYLOAD FOR REAL HARDWARE. The sim hand is the 0.357 kg rubber hand; the
   real robot carries a Dex3 hand (~0.53 kg) + wrist camera. Hand payload is
   now add (0.25, 3.0) kg per hand: floor = permanent Dex3+camera surplus
   (never trains below real hardware mass), ceiling = 2 kg cargo per hand
   requirement plus margin. A torso payload event (-1.0, 5.0) kg is added
   (HOMIE trains with (-5, +10) kg).
5. COM ANCHORING. New idle_base_motion penalty pins the pelvis in place
   whenever no locomotion is commanded -- fixes post-stop drift and forces
   in-place balancing (not stepping) under arm motion + payload. New
   feet_lateral_distance term keeps a stable stance width (HOMIE band
   0.20-0.35 m) so half-squat + arms-forward poses stop being tippy.
6. REGULARIZERS from the references that were missing: joint_vel_l2 (-1e-4,
   HOMIE dof_vel) on the RL-controlled joints; fell_over tightened 70->60 deg
   (HOMIE terminates at ~53 deg).
7. PUSHES dialed back to reference levels (xy +-0.7 every 3-5 s vs v6's
   +-0.8 every 2-4 s; HOMIE uses 0.5 every 4 s). Robustness now comes from
   payload/CoM randomization + idle_base_motion, not from constant shoving,
   which was likely a contributor to the >10k training collapse.
"""

import math

from src.assets.robots import (
  G1_23DOF_ACTION_SCALE,
  G1_23DOF_DEPLOY_ACTION_SCALE,
  get_g1_23dof_deploy_robot_cfg,
  get_g1_23dof_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RayCastSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.envs.mdp import dr
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from src.tasks.loco_manip.velocity_env_cfg import make_velocity_env_cfg
import src.tasks.loco_manip.mdp as lm_mdp
from src.tasks.loco_manip.mdp import BaseHeightCommandCfg, UpperBodyPoseActionCfg


# Joint partition for the loco-manipulation carve-out.
# The RL policy controls the lower body (12 legs + waist_yaw = 13 joints); the
# arms (5 joints/side: shoulder p/r/y, elbow, wrist_roll) are driven externally.
LOWER_BODY_ACTUATORS = (
  r".*_hip_pitch_joint",
  r".*_hip_roll_joint",
  r".*_hip_yaw_joint",
  r".*_knee_joint",
  r".*_ankle_pitch_joint",
  r".*_ankle_roll_joint",
  r"waist_yaw_joint",
)
ARM_JOINTS = (
  r".*_shoulder_pitch_joint",
  r".*_shoulder_roll_joint",
  r".*_shoulder_yaw_joint",
  r".*_elbow_joint",
  r".*_wrist_roll_joint",
)
_ARM_TOKENS = ("shoulder", "elbow", "wrist")

# Curriculum timing. common_step_counter / the action-term step counters count
# policy steps; one training iteration = 24 policy steps (num_steps_per_env).
_ITER = 24
_CURRICULUM_END_STEPS = 8000 * _ITER  # all ramps saturate at ~8k iterations

# Set True when RESUMING a policy already trained past the 8k curriculum
# freeze (--agent.resume True). All curriculum counters are env-side and
# restart at zero in a new process, which would silently re-soften the task
# (shallow squats, slow commands, damped arms) for thousands of iterations.
# This pins every ramp at its final value instead. Set back to False for
# from-scratch runs.
RESUME_AT_FULL_DISTRIBUTION = False


def _arm_pose(
  pitch: float, roll: float, yaw: float, elbow: float, wrist: float = 0.0
) -> dict[str, float]:
  """Symmetric arm pose; right side mirrors roll/yaw/wrist signs."""
  return {
    "left_shoulder_pitch_joint": pitch,
    "right_shoulder_pitch_joint": pitch,
    "left_shoulder_roll_joint": roll,
    "right_shoulder_roll_joint": -roll,
    "left_shoulder_yaw_joint": yaw,
    "right_shoulder_yaw_joint": -yaw,
    "left_elbow_joint": elbow,
    "right_elbow_joint": elbow,
    "left_wrist_roll_joint": wrist,
    "right_wrist_roll_joint": -wrist,
  }


# Deployment-pose anchors for the arm curriculum. Signs: negative shoulder
# pitch raises the arm forward/up (axis +y); default hang is pitch 0.35,
# elbow 0.87, roll +-0.18. Poses target the actual production tasks: carrying
# boxes bimanually, reaching for boxes/fruit on tables and shelves, and
# floor-level picking (paired with the squat command).
TASK_ARM_POSES = (
  _arm_pose(pitch=-0.10, roll=0.10, yaw=0.0, elbow=1.20),  # box carry at waist
  _arm_pose(pitch=-0.50, roll=0.12, yaw=0.0, elbow=1.00),  # box carry at chest
  _arm_pose(pitch=-0.90, roll=0.10, yaw=0.0, elbow=0.30),  # forward reach (table pick)
  _arm_pose(pitch=0.60, roll=0.15, yaw=0.0, elbow=0.15),  # low pick (with deep squat)
  _arm_pose(pitch=-1.60, roll=0.10, yaw=0.0, elbow=0.40),  # high reach (shelf/fruit)
  _arm_pose(pitch=0.35, roll=0.18, yaw=0.0, elbow=0.87),  # rest / carry at side
)

# Noise half-widths (rad) around each anchor: enough spread to cover different
# box widths / grasp heights / asymmetric reaches without becoming random
# flailing. Yaw/wrist get more freedom (fine orientation of the grasp).
TASK_ARM_POSE_NOISE = {
  r".*_shoulder_pitch_joint": 0.25,
  r".*_shoulder_roll_joint": 0.15,
  r".*_shoulder_yaw_joint": 0.30,
  r".*_elbow_joint": 0.25,
  r".*_wrist_roll_joint": 0.50,
}


def unitree_g1_23dof_rough_env_cfg(
  play: bool = False, deploy_gains: bool = False
) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1-23DOF rough terrain velocity configuration.

  Args:
    deploy_gains: Train with deployment-grade PD gains (the FixStand /
      unitree_rl_gym table: hips 100, knee 150, ankles 40; waist 200; arms
      40/10) and the uniform 0.25 action scale, instead of the soft
      first-principles gains (hip_pitch kp 40.2, arms 14.3). Tests whether
      hardware instability stems from the soft trained closed loop.
      Checkpoints do NOT transfer between the two gain variants; the exported
      policy's params/deploy.yaml stiffness/damping/scale must match.
  """
  cfg = make_velocity_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.sim.nconmax = 48

  cfg.scene.entities = {
    "robot": get_g1_23dof_deploy_robot_cfg()
    if deploy_gains
    else get_g1_23dof_robot_cfg()
  }

  # Set raycast sensor frame to G1-23DOF pelvis.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      sensor.frame.name = "pelvis"

  site_names = ("left_foot", "right_foot")
  geom_names = tuple(
    f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)
  )

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    self_collision_cfg,
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  ##
  # Actions: lower-body RL carve-out + task-focused arm curriculum.
  ##

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.actuator_names = LOWER_BODY_ACTUATORS
  if deploy_gains:
    # unitree_rl_gym deployment convention: uniform scale with the deploy
    # gain table.
    joint_pos_action.scale = G1_23DOF_DEPLOY_ACTION_SCALE
  else:
    joint_pos_action.scale = {
      k: v
      for k, v in G1_23DOF_ACTION_SCALE.items()
      if not any(tok in k for tok in _ARM_TOKENS)
    }
  cfg.actions["upper_body_pose"] = UpperBodyPoseActionCfg(
    entity_name="robot",
    joint_names=ARM_JOINTS,
    sample_range_scale=0.5,  # workspace of the 30% uniform (robustness) samples
    # 70% of goals are deployment poses (carry/reach/pick) + noise; the rest
    # stays uniform so the policy never overfits to only the anchor poses.
    task_poses=TASK_ARM_POSES,
    task_pose_prob=0.7,
    task_pose_noise=TASK_ARM_POSE_NOISE,
    # Stretch the 0->1 arm-motion ramp to ~8k iterations (was ~4.2k) so the
    # difficulty build-up is gradual across a 20k-iteration run.
    ratio_curriculum_steps=_CURRICULUM_END_STEPS,
  )

  cfg.viewer.body_name = "torso_link"

  ##
  # Commands: capped velocities + decoupled height (squat) command.
  ##

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 1.15
  # Stage-1 command distribution (see command_mix curriculum below): mostly
  # walking, at conservative speeds. HOMIE-level caps; the old 2.0 m/s sprint
  # stage is gone -- it is the prime suspect for the >10k training collapse
  # and is useless for box/fruit handling work.
  twist_cmd.rel_standing_envs = 0.2
  twist_cmd.ranges.lin_vel_x = (-0.5, 1.0)
  twist_cmd.ranges.lin_vel_y = (-0.4, 0.4)
  twist_cmd.ranges.ang_vel_z = (-0.8, 0.8)

  # Target base-height (squat) command + observation, so the robot can lower
  # itself to reach low objects while staying balanced.
  cfg.commands["base_height"] = BaseHeightCommandCfg(
    entity_name="robot",
    resampling_time_range=(3.0, 8.0),
    # floor 0.12 for deep floor-picking; top 0.73 = tallest standing height (a
    # lightly bent knee -> stable, matches the deployment cap). Deep squats are
    # reached via the depth curriculum. Walking is allowed in [walk_min_height,
    # 0.73]; walk_min_height starts at 0.71 (walk-only ~ nominal height) and is
    # lowered by the command_mix curriculum (mixed squat-walk comes late).
    height_range=(0.12, 0.73),
    walk_min_height=0.71,
    floor_curriculum_steps=_CURRICULUM_END_STEPS,
  )
  for _group in ("actor", "critic"):
    cfg.observations[_group].terms["height_command"] = ObservationTermCfg(
      func=lm_mdp.generated_commands,
      params={"command_name": "base_height"},
    )

  cfg.observations["critic"].terms["foot_height"].params[
    "asset_cfg"
  ].site_names = site_names

  ##
  # Domain randomization: friction, CoM, payloads, pushes.
  ##

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)
  # Widened base-CoM randomization, mainly fore-aft (x), so the policy is
  # robust to the forward CoM shift a carried box induces (on top of the hand
  # payload). y/z kept modest.
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.10, 0.10),
    1: (-0.06, 0.06),
    2: (-0.05, 0.05),
  }

  # Hand payload = permanent hardware surplus + carried cargo, added to the
  # 0.357 kg rubber-hand body. Floor 0.25 kg: the real wrist carries a Dex3
  # hand (~0.53 kg) + wrist camera, i.e. ~0.25 kg MORE than the sim hand at
  # all times -- the policy must never train below real hardware mass.
  # Ceiling 3.0 kg: covers the >= 2 kg-per-hand cargo requirement (~4-5 kg
  # bimanual box) with margin. Uniform per env each reset, so the population
  # always spans hands-only -> fully loaded.
  cfg.events["hand_payload"] = EventTermCfg(
    mode="reset",
    func=dr.body_mass,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=(r".*_wrist_roll_rubber_hand",)),
      "operation": "add",
      "ranges": (0.25, 3.0),
    },
  )
  # Torso payload (backpack/battery/anything strapped on + model error).
  # HOMIE trains with (-5, +10) kg on the base; a moderate band is enough here
  # since the hand payload already stresses the CoM.
  cfg.events["torso_payload"] = EventTermCfg(
    mode="reset",
    func=dr.body_mass,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
      "operation": "add",
      "ranges": (-1.0, 5.0),
    },
  )

  # Push recovery: reference-level pushes (HOMIE: xy 0.5 every 4 s). v6's
  # +-0.8 every 2-4 s over-stressed training; robustness now also comes from
  # payload DR + the idle_base_motion anchor below.
  cfg.events["push_robot"].interval_range_s = (3.0, 5.0)
  cfg.events["push_robot"].params["velocity_range"] = {
    "x": (-0.7, 0.7),
    "y": (-0.7, 0.7),
    "z": (-0.3, 0.3),
    "roll": (-0.4, 0.4),
    "pitch": (-0.4, 0.4),
    "yaw": (-0.6, 0.6),
  }

  ##
  # Rewards.
  ##

  # The pose reward only regularizes the RL-controlled lower body. Arm joints
  # are driven externally (curriculum / IL), so they are excluded here.
  cfg.rewards["pose"].params["asset_cfg"].joint_names = LOWER_BODY_ACTUATORS
  # Standing std: loose on the squat joints (hip_pitch/knee/ankle_pitch) so the
  # legs are free to bend when a low base-height (squat) is commanded; tight on
  # the lateral/yaw joints to preserve balance. Squat depth is driven by the
  # track_base_height reward rather than by pose regularization.
  cfg.rewards["pose"].params["std_standing"] = {
    r".*hip_pitch.*": 0.8,
    r".*knee.*": 0.8,
    r".*ankle_pitch.*": 0.4,
    r".*hip_roll.*": 0.05,
    r".*hip_yaw.*": 0.05,
    r".*ankle_roll.*": 0.05,
    r".*waist_yaw.*": 0.05,
  }
  cfg.rewards["pose"].params["std_walking"] = {
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.15,
    r".*hip_yaw.*": 0.15,
    r".*knee.*": 0.5,
    r".*ankle_pitch.*": 0.15,
    r".*ankle_roll.*": 0.1,
    r".*waist_yaw.*": 0.15,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.25,
    r".*hip_yaw.*": 0.25,
    r".*knee.*": 0.5,
    r".*ankle_pitch.*": 0.25,
    r".*ankle_roll.*": 0.1,
    r".*waist_yaw.*": 0.25,
  }

  cfg.rewards["body_orientation_l2"].params["asset_cfg"].body_names = ("torso_link",)
  # Strong anti-tilt for an upright, stable torso (HOMIE: orientation -1.5).
  cfg.rewards["body_orientation_l2"].weight = -1.5
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.rewards["foot_clearance"].params["asset_cfg"].site_names = site_names
  cfg.rewards["foot_slip"].params["asset_cfg"].site_names = site_names

  # Marching gait (avoid foot-drag / dust scooping on loose ground):
  # 1) raise the swing-clearance target so the foot tracks ~0.15 m whenever it
  #    moves horizontally (lift before travel), and
  # 2) a dedicated anti-scoop term that forbids forward motion of a swinging
  #    foot while it is still low (<0.07 m), enforcing lift-then-place.
  cfg.rewards["foot_clearance"].params["target_height"] = 0.15
  cfg.rewards["feet_drag"] = RewardTermCfg(
    func=lm_mdp.feet_drag,
    weight=-0.5,
    params={
      "sensor_name": "feet_ground_contact",
      "z_threshold": 0.07,
      "command_name": "twist",
      "command_threshold": 0.1,
      "asset_cfg": SceneEntityCfg("robot", site_names=site_names),
    },
  )
  # Deep squats (down to ~0.12 m) inherently fold the thighs against the torso,
  # producing soft self-contacts. Soften this penalty (lower weight, higher
  # force threshold) so it only flags hard collisions and does not fight the
  # required squat.
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-0.25,
    params={"sensor_name": self_collision_cfg.name, "force_threshold": 50.0},
  )

  # Track the commanded base height (squat).
  cfg.rewards["track_base_height"] = RewardTermCfg(
    func=lm_mdp.track_base_height,
    weight=2.0,
    params={
      "command_name": "base_height",
      "ankle_sole_distance": 0.02,
      "asset_cfg": SceneEntityCfg("robot", site_names=site_names),
    },
  )

  # Remove the position-based `stand_still` (it fought commanded squats and
  # created a straight-vs-bent knee cliff at the gate height). Idle stillness
  # is handled by the motion-based terms below.
  cfg.rewards.pop("stand_still", None)

  # Keep the feet planted and still whenever idle (no locomotion command), at
  # ANY commanded height (threshold above the 0.73 max so it also covers
  # standing). Penalizes foot horizontal speed + leaving the ground, so it
  # holds whatever posture track_base_height dictates without pulling the legs
  # toward a straight default pose. Gated to idle only; walking is unaffected.
  cfg.rewards["squat_feet_still"] = RewardTermCfg(
    func=lm_mdp.squat_feet_still,
    weight=-0.5,
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "height_command_name": "base_height",
      "height_threshold": 0.80,
      "command_threshold": 0.1,
      "asset_cfg": SceneEntityCfg("robot", site_names=site_names),
    },
  )

  # CoM anchor: when idle, the pelvis itself must be still (xy velocity + yaw
  # rate). This is what makes the robot stop crisply on command (no extra
  # stabilization command needed) and hold its ground while squatting,
  # reaching, and carrying payload -- balance is corrected through the ankles
  # and hips instead of by drifting or stepping. After a push it drives the
  # fastest possible return to rest.
  cfg.rewards["idle_base_motion"] = RewardTermCfg(
    func=lm_mdp.idle_base_motion,
    weight=-1.5,
    params={"command_name": "twist", "command_threshold": 0.1},
  )

  # Stance-width band (HOMIE: feet/knee lateral distance 0.20-0.35 m). A
  # too-narrow stance is what tips the robot in half-squat + arms-forward
  # poses; too wide blocks walking.
  cfg.rewards["feet_distance"] = RewardTermCfg(
    func=lm_mdp.feet_lateral_distance,
    weight=-1.0,
    params={
      "min_distance": 0.20,
      "max_distance": 0.35,
      "asset_cfg": SceneEntityCfg("robot", site_names=site_names),
    },
  )

  # Velocity tracking: push the policy to actually reach the commanded speed
  # (counters the conservative "baby steps" gait under arm motion), and weight
  # yaw tracking up (the weakest axis without arm counter-rotation).
  cfg.rewards["track_linear_velocity"].weight = 1.5
  cfg.rewards["track_angular_velocity"].weight = 1.75
  # Heavier action-rate penalty for smoother, less jittery motion (sim2real).
  cfg.rewards["action_rate_l2"].weight = -0.1
  # Joint-velocity regularizer on the RL-controlled joints (HOMIE dof_vel
  # -1e-4): damps the twitchy leg oscillations that erode real-robot stability.
  cfg.rewards["joint_vel_l2"] = RewardTermCfg(
    func=envs_mdp.joint_vel_l2,
    weight=-1e-4,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=LOWER_BODY_ACTUATORS)},
  )
  # HOMIE-style feet_air_time reward that discourages shuffling.
  cfg.rewards["feet_air_time"] = RewardTermCfg(
    func=lm_mdp.feet_air_time,
    weight=0.05,
    params={
      "sensor_name": "feet_ground_contact",
      "threshold": 0.4,
      "command_name": "twist",
      "command_threshold": 0.1,
    },
  )

  ##
  # Terminations.
  ##

  # Tighter fall cutoff (HOMIE terminates at ~53 deg): near-horizontal states
  # are unrecoverable; letting episodes linger there just pollutes the batch.
  cfg.terminations["fell_over"].params["limit_angle"] = math.radians(60.0)

  ##
  # Curriculum: velocity ranges + command-distribution mix, sized for 20k it.
  ##

  cfg.curriculum["command_vel"].params["velocity_stages"] = [
    {
      "step": 0,
      "lin_vel_x": (-0.5, 1.0),
      "lin_vel_y": (-0.4, 0.4),
      "ang_vel_z": (-0.8, 0.8),
    },
    {
      "step": 6000 * _ITER,
      "lin_vel_x": (-0.8, 1.2),
      "lin_vel_y": (-0.5, 0.5),
      "ang_vel_z": (-1.0, 1.0),
    },
  ]
  # Curriculum by command distribution: walk-dominant first, then add
  # standing squats, finally squat-while-walking (mixed) once the arm-motion
  # ramp is nearly complete.
  cfg.curriculum["command_mix"] = CurriculumTermCfg(
    func=lm_mdp.command_mix,
    params={
      "twist_command_name": "twist",
      "height_command_name": "base_height",
      "stages": [
        # ~80% walk near nominal height, 20% stand/squat, no mixed.
        {"step": 0, "rel_standing_envs": 0.20, "walk_min_height": 0.71},
        # More standing squats, shallow squat-walking appears.
        {"step": 5000 * _ITER, "rel_standing_envs": 0.30, "walk_min_height": 0.66},
        # Full mix: deep standing squats + walking anywhere in [0.60, 0.73],
        # with the arm ramp and squat floor saturating at 8k as well.
        {"step": 8000 * _ITER, "rel_standing_envs": 0.30, "walk_min_height": 0.60},
      ],
    },
  )

  # Resume mode: pin every env-side ramp at its saturated (post-8k) value so a
  # resumed policy keeps training on the distribution it was trained on.
  if RESUME_AT_FULL_DISTRIBUTION and not play:
    upper_body = cfg.actions["upper_body_pose"]
    assert isinstance(upper_body, UpperBodyPoseActionCfg)
    upper_body.init_ratio = 1.0  # full arm motion immediately
    base_height_cmd = cfg.commands["base_height"]
    assert isinstance(base_height_cmd, BaseHeightCommandCfg)
    base_height_cmd.floor_curriculum_start = base_height_cmd.height_range[0]  # 0.12
    base_height_cmd.walk_min_height = 0.60
    twist_cmd.rel_standing_envs = 0.30
    twist_cmd.ranges.lin_vel_x = (-0.8, 1.2)
    twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
    twist_cmd.ranges.ang_vel_z = (-1.0, 1.0)
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
      {
        "step": 0,
        "lin_vel_x": (-0.8, 1.2),
        "lin_vel_y": (-0.5, 0.5),
        "ang_vel_z": (-1.0, 1.0),
      },
    ]
    cfg.curriculum["command_mix"].params["stages"] = [
      {"step": 0, "rel_standing_envs": 0.30, "walk_min_height": 0.60},
    ]

  # Apply play mode overrides.
  if play:
    # Effectively infinite episode length.
    cfg.episode_length_s = int(1e9)

    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )

    if cfg.scene.terrain is not None:
      if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.scene.terrain.terrain_generator.num_cols = 5
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def unitree_g1_23dof_flat_env_cfg(
  play: bool = False, deploy_gains: bool = False
) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1-23DOF flat terrain velocity configuration."""
  cfg = unitree_g1_23dof_rough_env_cfg(play=play, deploy_gains=deploy_gains)

  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  # Switch to flat terrain.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  # Remove raycast sensor and height scan (no terrain to scan).
  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
  )
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]

  # Disable terrain curriculum (not present in play mode since rough clears all).
  cfg.curriculum.pop("terrain_levels", None)

  if play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-0.5, 1.0)
    twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
    twist_cmd.ranges.ang_vel_z = (-0.5, 0.5)

  return cfg
