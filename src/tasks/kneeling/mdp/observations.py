from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def body_height(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """World-frame height of the selected body or bodies.

    The quick kneeling task uses a flat plane, so world z is also height above
    the floor. The returned shape is ``[num_envs, num_selected_bodies]``.
    """
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2]


def contact_state(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """Binary contact state from a contact sensor, flattened per environment."""
    sensor: ContactSensor = env.scene[sensor_name]
    found = sensor.data.found
    if found is None:
        raise RuntimeError(f"Contact sensor '{sensor_name}' does not provide 'found'.")
    return (found > 0).float().reshape(env.num_envs, -1)
