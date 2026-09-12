from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _single_body_height(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    z = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2]
    if z.shape[1] != 1:
        raise ValueError("This reward expects exactly one selected body.")
    return z[:, 0]


def _single_body_quat(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    quat = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]
    if quat.shape[1] != 1:
        raise ValueError("This reward expects exactly one selected body.")
    return quat[:, 0, :]


def _single_site_pose(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
) -> tuple[torch.Tensor, torch.Tensor]:
    asset: Entity = env.scene[asset_cfg.name]
    pos = asset.data.site_pos_w[:, asset_cfg.site_ids, :]
    quat = asset.data.site_quat_w[:, asset_cfg.site_ids, :]
    if pos.shape[1] != 1:
        raise ValueError("This reward expects exactly one selected site.")
    return pos[:, 0, :], quat[:, 0, :]


def _contact_state(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_name]
    found = sensor.data.found
    if found is None:
        raise RuntimeError(f"Contact sensor '{sensor_name}' does not provide 'found'.")
    return (found > 0).float().reshape(env.num_envs, -1)


def _contact_mask(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    return _contact_state(env, sensor_name).any(dim=1).float()


def _selected_contact(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    contact_index: int,
) -> torch.Tensor:
    state = _contact_state(env, sensor_name)
    if contact_index < 0 or contact_index >= state.shape[1]:
        raise IndexError(
            f"Contact index {contact_index} is invalid for sensor '{sensor_name}' "
            f"with shape {tuple(state.shape)}."
        )
    return state[:, contact_index]


def body_height_tracking_exp(
    env: ManagerBasedRlEnv,
    target_height: float,
    std: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    z = _single_body_height(env, asset_cfg)
    return torch.exp(-torch.square(z - target_height) / (std**2))


def body_height_error_l1(
    env: ManagerBasedRlEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Dense absolute height error. Use with a negative reward weight."""
    z = _single_body_height(env, asset_cfg)
    return torch.abs(z - target_height)


def body_height_band_reward(
    env: ManagerBasedRlEnv,
    minimum_height: float,
    maximum_height: float,
    transition_width: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Smooth reward for keeping a body inside a desired height interval."""
    z = _single_body_height(env, asset_cfg)
    above_min = torch.sigmoid((z - minimum_height) / transition_width)
    below_max = torch.sigmoid((maximum_height - z) / transition_width)
    return above_min * below_max


def knee_height_gap_error_l1(
    env: ManagerBasedRlEnv,
    target_gap: float,
    lower_knee_cfg: SceneEntityCfg,
    upper_knee_cfg: SceneEntityCfg,
) -> torch.Tensor:
    lower_z = _single_body_height(env, lower_knee_cfg)
    upper_z = _single_body_height(env, upper_knee_cfg)
    actual_gap = upper_z - lower_z
    return torch.abs(actual_gap - target_gap)


def minimum_body_height_reward(
    env: ManagerBasedRlEnv,
    minimum_height: float,
    transition_width: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    z = _single_body_height(env, asset_cfg)
    return torch.sigmoid((z - minimum_height) / transition_width)


def contact_reward(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    return _contact_mask(env, sensor_name)


def no_contact_reward(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    return 1.0 - _contact_mask(env, sensor_name)


def selected_foot_contact_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    foot_index: int,
) -> torch.Tensor:
    return _selected_contact(env, sensor_name, foot_index)


def selected_foot_no_contact_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    foot_index: int,
) -> torch.Tensor:
    return 1.0 - _selected_contact(env, sensor_name, foot_index)


def flat_support_foot_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    foot_index: int,
    target_site_height: float,
    height_std: float,
    tilt_std: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Reward a selected support foot only when it is contacting and flat.

    The selected site is expected to be located on the sole. The reward is the
    product of three factors: ground contact, sole-site height near the floor,
    and the site's local z-axis aligned with world up. A toe/heel/edge-only
    contact therefore receives little reward.
    """
    contact = _selected_contact(env, sensor_name, foot_index)
    site_pos_w, site_quat_w = _single_site_pose(env, asset_cfg)

    local_up = torch.zeros((env.num_envs, 3), device=env.device)
    local_up[:, 2] = 1.0
    site_up_w = quat_apply(site_quat_w, local_up)

    # sin(theta)^2 is zero when the sole is horizontal.
    tilt_error = torch.sum(torch.square(site_up_w[:, :2]), dim=1)
    flatness = torch.exp(-tilt_error / (tilt_std**2))
    height = torch.exp(
        -torch.square(site_pos_w[:, 2] - target_site_height) / (height_std**2)
    )
    return contact * flatness * height


def support_foot_tilt_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Dense sole-tilt penalty, independent of whether the foot is contacting."""
    _, site_quat_w = _single_site_pose(env, asset_cfg)
    local_up = torch.zeros((env.num_envs, 3), device=env.device)
    local_up[:, 2] = 1.0
    site_up_w = quat_apply(site_quat_w, local_up)
    return torch.sum(torch.square(site_up_w[:, :2]), dim=1)


def body_lateral_tilt_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize side lean while allowing forward/backward torso pitch.

    Gravity projected into the torso frame has a y component when the torso
    rolls sideways. Its x component, which mainly reflects pitch, is not
    penalized here.
    """
    asset: Entity = env.scene[asset_cfg.name]
    body_quat_w = _single_body_quat(env, asset_cfg)
    gravity_w = asset.data.gravity_vec_w.expand(env.num_envs, -1)
    gravity_b = quat_apply_inverse(body_quat_w, gravity_w)
    return torch.square(gravity_b[:, 1])


def knee_approach_speed_penalty(
    env: ManagerBasedRlEnv,
    activation_height: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    z = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2]
    vz = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, 2]
    if z.shape[1] != 1:
        raise ValueError("This reward expects exactly one selected body.")
    near_floor = torch.clamp(
        (activation_height - z[:, 0]) / activation_height, 0.0, 1.0
    )
    downward_speed = torch.relu(-vz[:, 0])
    return near_floor * torch.square(downward_speed)


def excessive_contact_force_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    force_threshold: float,
) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_name]
    force = sensor.data.force
    if force is None:
        raise RuntimeError(f"Contact sensor '{sensor_name}' does not provide 'force'.")
    force_mag = (
        torch.linalg.vector_norm(force, dim=-1)
        .reshape(env.num_envs, -1)
        .max(dim=1)
        .values
    )
    excess = torch.relu(force_mag - force_threshold) / force_threshold
    return torch.square(excess)


def planar_root_velocity_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_link_lin_vel_b[:, :2]), dim=1)


def kneeling_hold_bonus(
    env: ManagerBasedRlEnv,
    target_knee_sensor: str,
    other_knee_sensor: str,
    feet_sensor: str,
    support_foot_index: int,
    non_support_foot_index: int,
    target_pelvis_height: float,
    pelvis_height_tolerance: float,
    other_knee_min_height: float,
    support_foot_target_height: float,
    support_foot_height_tolerance: float,
    support_foot_min_up_z: float,
    pelvis_cfg: SceneEntityCfg,
    other_knee_cfg: SceneEntityCfg,
    support_foot_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Sparse success bonus for a physically recognizable one-knee kneel."""
    target_contact = _contact_mask(env, target_knee_sensor)
    other_contact = _contact_mask(env, other_knee_sensor)
    support_contact = _selected_contact(env, feet_sensor, support_foot_index)
    non_support_contact = _selected_contact(env, feet_sensor, non_support_foot_index)

    pelvis_z = _single_body_height(env, pelvis_cfg)
    other_knee_z = _single_body_height(env, other_knee_cfg)
    foot_pos_w, foot_quat_w = _single_site_pose(env, support_foot_cfg)

    local_up = torch.zeros((env.num_envs, 3), device=env.device)
    local_up[:, 2] = 1.0
    foot_up_w = quat_apply(foot_quat_w, local_up)

    pelvis_ok = (
        torch.abs(pelvis_z - target_pelvis_height) < pelvis_height_tolerance
    ).float()
    other_knee_ok = (other_knee_z > other_knee_min_height).float()
    foot_height_ok = (
        torch.abs(foot_pos_w[:, 2] - support_foot_target_height)
        < support_foot_height_tolerance
    ).float()
    foot_flat_ok = (foot_up_w[:, 2] > support_foot_min_up_z).float()

    return (
        target_contact
        * (1.0 - other_contact)
        * support_contact
        * (1.0 - non_support_contact)
        * pelvis_ok
        * other_knee_ok
        * foot_height_ok
        * foot_flat_ok
    )