"""Reward-only left-knee kneeling configuration for the Unitree G1-23DOF.

Success means:
- left knee/shin contacts the floor;
- right knee remains off the floor;
- right sole is flat and contacting the floor;
- left foot is not used as a second support foot;
- pelvis is lowered to about 0.30 m;
- torso may pitch forward, but strong sideways lean is discouraged.
"""

from __future__ import annotations

import copy
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from src.tasks.loco_manip.config.g1_23dof.env_cfgs import (
    unitree_g1_23dof_flat_env_cfg,
)
from src.tasks.loco_manip.mdp import BaseHeightCommandCfg, UpperBodyPoseActionCfg
import src.tasks.kneeling.mdp as kneel_mdp


LEFT_KNEE = SceneEntityCfg("robot", body_names=("left_knee_link",))
RIGHT_KNEE = SceneEntityCfg("robot", body_names=("right_knee_link",))
PELVIS = SceneEntityCfg("robot", body_names=("pelvis",))
TORSO = SceneEntityCfg("robot", body_names=("torso_link",))
RIGHT_FOOT_SITE = SceneEntityCfg("robot", site_names=("right_foot",))

# The G1 sole site is defined at the bottom of the foot collision geometry.
# Therefore, a flat foot on a plane should put the site close to world z = 0.
LEFT_KNEE_TARGET_Z = 0.10
PELVIS_TARGET_Z = 0.30
PELVIS_MIN_Z = 0.22
PELVIS_MAX_Z = 0.36
RIGHT_KNEE_MIN_Z = 0.18
KNEE_HEIGHT_GAP = 0.18
RIGHT_FOOT_SITE_TARGET_Z = 0.0


def unitree_g1_23dof_left_kneel_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Create a stationary reward-only one-leg kneeling task."""
    cfg = unitree_g1_23dof_flat_env_cfg(play=False)

    left_knee_contact = ContactSensorCfg(
        name="left_knee_ground_contact",
        primary=ContactMatch(
            mode="body",
            pattern=r"^left_knee_link$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        history_length=4,
    )
    right_knee_contact = ContactSensorCfg(
        name="right_knee_ground_contact",
        primary=ContactMatch(
            mode="body",
            pattern=r"^right_knee_link$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        history_length=4,
    )
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
        left_knee_contact,
        right_knee_contact,
    )

    # No walking or turning.
    twist = cfg.commands["twist"]
    assert isinstance(twist, UniformVelocityCommandCfg)
    twist.ranges.lin_vel_x = (0.0, 0.0)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (0.0, 0.0)
    twist.ranges.heading = None
    twist.heading_command = False
    twist.rel_standing_envs = 1.0
    twist.resampling_time_range = (1000.0, 1000.0)
    twist.debug_vis = False

    # Keep the existing height command in the observation, but use a direct
    # pelvis-body reward below so the meaning is unambiguous.
    height = cfg.commands["base_height"]
    assert isinstance(height, BaseHeightCommandCfg)
    height.height_range = (PELVIS_TARGET_Z, PELVIS_TARGET_Z)
    height.walk_min_height = PELVIS_TARGET_Z
    height.floor_curriculum_start = PELVIS_TARGET_Z
    height.floor_curriculum_steps = 1
    height.resampling_time_range = (1000.0, 1000.0)

    # Hold arms at their default pose.
    upper_body = cfg.actions["upper_body_pose"]
    assert isinstance(upper_body, UpperBodyPoseActionCfg)
    upper_body.init_ratio = 0.0
    upper_body.sample_range_scale = 0.0
    upper_body.ratio_curriculum_steps = 1
    upper_body.resample_steps = 1000000

    extra_observations = {
        "left_knee_height": ObservationTermCfg(
            func=kneel_mdp.body_height,
            params={"asset_cfg": LEFT_KNEE},
        ),
        "right_knee_height": ObservationTermCfg(
            func=kneel_mdp.body_height,
            params={"asset_cfg": RIGHT_KNEE},
        ),
        "left_knee_contact": ObservationTermCfg(
            func=kneel_mdp.contact_state,
            params={"sensor_name": left_knee_contact.name},
        ),
        "right_knee_contact": ObservationTermCfg(
            func=kneel_mdp.contact_state,
            params={"sensor_name": right_knee_contact.name},
        ),
        "feet_contact": ObservationTermCfg(
            func=kneel_mdp.contact_state,
            params={"sensor_name": "feet_ground_contact"},
        ),
    }
    for group_name in ("actor", "critic"):
        cfg.observations[group_name].terms.update(copy.deepcopy(extra_observations))

    # Deterministic feasibility test.
    for event_name in (
        "push_robot",
        "hand_payload",
        "encoder_bias",
        "base_com",
        "torso_payload",
    ):
        cfg.events.pop(event_name, None)

    cfg.events["reset_base"].params["pose_range"] = {
        "x": (0.0, 0.0),
        "y": (0.0, 0.0),
        "z": (0.0, 0.0),
        "yaw": (0.0, 0.0),
    }
    cfg.events["reset_base"].params["velocity_range"] = {}
    cfg.events["reset_robot_joints"].params["position_range"] = (-0.08, 0.08)
    cfg.events["reset_robot_joints"].params["velocity_range"] = (-0.02, 0.02)

    if "foot_friction" in cfg.events:
        cfg.events["foot_friction"].params["ranges"] = (0.9, 0.9)

    cfg.curriculum = {}

    cfg.rewards = {
        # Force the robot to lower rather than remain standing.
        "pelvis_height_error": RewardTermCfg(
            func=kneel_mdp.body_height_error_l1,
            weight=-20.0,
            params={
                "target_height": PELVIS_TARGET_Z,
                "asset_cfg": copy.deepcopy(PELVIS),
            },
        ),
        "pelvis_height_band": RewardTermCfg(
            func=kneel_mdp.body_height_band_reward,
            weight=4.0,
            params={
                "minimum_height": PELVIS_MIN_Z,
                "maximum_height": PELVIS_MAX_Z,
                "transition_width": 0.025,
                "asset_cfg": copy.deepcopy(PELVIS),
            },
        ),
        "left_knee_height": RewardTermCfg(
            func=kneel_mdp.body_height_error_l1,
            weight=-14.0,
            params={
                "target_height": LEFT_KNEE_TARGET_Z,
                "asset_cfg": copy.deepcopy(LEFT_KNEE),
            },
        ),
        "left_knee_contact": RewardTermCfg(
            func=kneel_mdp.contact_reward,
            weight=15.0,
            params={"sensor_name": left_knee_contact.name},
        ),
        "right_knee_clearance": RewardTermCfg(
            func=kneel_mdp.minimum_body_height_reward,
            weight=0.75,
            params={
                "minimum_height": RIGHT_KNEE_MIN_Z,
                "transition_width": 0.03,
                "asset_cfg": copy.deepcopy(RIGHT_KNEE),
            },
        ),
        "right_knee_no_contact": RewardTermCfg(
            func=kneel_mdp.no_contact_reward,
            weight=1.0,
            params={"sensor_name": right_knee_contact.name},
        ),
        "knee_height_gap": RewardTermCfg(
            func=kneel_mdp.knee_height_gap_error_l1,
            weight=-6.0,
            params={
                "target_gap": KNEE_HEIGHT_GAP,
                "lower_knee_cfg": copy.deepcopy(LEFT_KNEE),
                "upper_knee_cfg": copy.deepcopy(RIGHT_KNEE),
            },
        ),
        # A binary foot-contact reward alone can be cheated with one edge or toe.
        # This term requires right-foot contact, sole height near zero, and a
        # horizontal sole orientation simultaneously.
        "right_foot_flat_contact": RewardTermCfg(
            func=kneel_mdp.flat_support_foot_reward,
            weight=12.0,
            params={
                "sensor_name": "feet_ground_contact",
                "foot_index": 1,
                "target_site_height": RIGHT_FOOT_SITE_TARGET_Z,
                "height_std": 0.025,
                "tilt_std": 0.18,
                "asset_cfg": copy.deepcopy(RIGHT_FOOT_SITE),
            },
        ),
        "right_foot_tilt": RewardTermCfg(
            func=kneel_mdp.support_foot_tilt_l2,
            weight=-2.0,
            params={"asset_cfg": copy.deepcopy(RIGHT_FOOT_SITE)},
        ),
        # Do not allow the left foot to become a second support point.
        "left_foot_no_contact": RewardTermCfg(
            func=kneel_mdp.selected_foot_no_contact_reward,
            weight=2.0,
            params={"sensor_name": "feet_ground_contact", "foot_index": 0},
        ),
        "kneeling_hold": RewardTermCfg(
            func=kneel_mdp.kneeling_hold_bonus,
            weight=35.0,
            params={
                "target_knee_sensor": left_knee_contact.name,
                "other_knee_sensor": right_knee_contact.name,
                "feet_sensor": "feet_ground_contact",
                "support_foot_index": 1,
                "non_support_foot_index": 0,
                "target_pelvis_height": PELVIS_TARGET_Z,
                "pelvis_height_tolerance": 0.08,
                "other_knee_min_height": RIGHT_KNEE_MIN_Z,
                "support_foot_target_height": RIGHT_FOOT_SITE_TARGET_Z,
                "support_foot_height_tolerance": 0.035,
                # cos(15 degrees): the support sole must be nearly horizontal.
                "support_foot_min_up_z": 0.966,
                "pelvis_cfg": copy.deepcopy(PELVIS),
                "other_knee_cfg": copy.deepcopy(RIGHT_KNEE),
                "support_foot_cfg": copy.deepcopy(RIGHT_FOOT_SITE),
            },
        ),
        # Allow forward torso pitch, but discourage sideways collapse.
        "torso_side_tilt": RewardTermCfg(
            func=kneel_mdp.body_lateral_tilt_l2,
            weight=-4.0,
            params={"asset_cfg": copy.deepcopy(TORSO)},
        ),
        "planar_drift": RewardTermCfg(
            func=kneel_mdp.planar_root_velocity_l2,
            weight=-0.75,
            params={},
        ),
        "base_angular_velocity": RewardTermCfg(
            func=kneel_mdp.body_angular_velocity_penalty,
            weight=-0.08,
            params={"asset_cfg": copy.deepcopy(TORSO)},
        ),
        "knee_approach_speed": RewardTermCfg(
            func=kneel_mdp.knee_approach_speed_penalty,
            weight=-0.75,
            params={
                "activation_height": 0.22,
                "asset_cfg": copy.deepcopy(LEFT_KNEE),
            },
        ),
        "knee_contact_force": RewardTermCfg(
            func=kneel_mdp.excessive_contact_force_penalty,
            weight=-0.50,
            params={
                "sensor_name": left_knee_contact.name,
                "force_threshold": 180.0,
            },
        ),
        "action_rate_l2": RewardTermCfg(
            func=kneel_mdp.action_rate_l2,
            weight=-0.03,
        ),
        "joint_acc_l2": RewardTermCfg(
            func=kneel_mdp.joint_acc_l2,
            weight=-2.0e-7,
        ),
        "joint_pos_limits": RewardTermCfg(
            func=kneel_mdp.joint_pos_limits,
            weight=-12.0,
        ),
        "termination": RewardTermCfg(
            func=kneel_mdp.is_terminated,
            weight=-100.0,
        ),
    }

    # No upright-torso reward: forward lean is allowed. The broad fall
    # termination remains only to reject near-horizontal collapse.
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=kneel_mdp.time_out, time_out=True),
        "fell_over": TerminationTermCfg(
            func=kneel_mdp.bad_orientation,
            params={"limit_angle": math.radians(70.0)},
        ),
    }

    cfg.episode_length_s = 8.0
    cfg.viewer.body_name = "pelvis"
    cfg.viewer.distance = 2.5
    cfg.viewer.elevation = -8.0
    cfg.viewer.azimuth = 90.0

    if play:
        cfg.episode_length_s = int(1e9)
        cfg.observations["actor"].enable_corruption = False
        cfg.events = {
            name: term
            for name, term in cfg.events.items()
            if name in ("reset_base", "reset_robot_joints", "foot_friction")
        }

    return cfg