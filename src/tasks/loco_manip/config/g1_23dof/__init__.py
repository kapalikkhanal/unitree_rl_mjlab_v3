from mjlab.tasks.registry import register_mjlab_task
from src.tasks.loco_manip.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  unitree_g1_23dof_flat_env_cfg,
  unitree_g1_23dof_rough_env_cfg,
)
from .rl_cfg import unitree_g1_23dof_ppo_runner_cfg

register_mjlab_task(
  task_id="Unitree-G1-23Dof-LocoManip-Rough",
  env_cfg=unitree_g1_23dof_rough_env_cfg(),
  play_env_cfg=unitree_g1_23dof_rough_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-23Dof-LocoManip-Flat",
  env_cfg=unitree_g1_23dof_flat_env_cfg(),
  play_env_cfg=unitree_g1_23dof_flat_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Deployment-grade PD gains variant (FixStand / unitree_rl_gym table, uniform
# 0.25 action scale). A/B test: does hardware instability come from the soft
# first-principles closed loop? Checkpoints do NOT transfer across variants;
# the exported params/deploy.yaml must carry the deploy-gains table.
register_mjlab_task(
  task_id="Unitree-G1-23Dof-LocoManip-Rough-DeployGains",
  env_cfg=unitree_g1_23dof_rough_env_cfg(deploy_gains=True),
  play_env_cfg=unitree_g1_23dof_rough_env_cfg(play=True, deploy_gains=True),
  rl_cfg=unitree_g1_23dof_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-23Dof-LocoManip-Flat-DeployGains",
  env_cfg=unitree_g1_23dof_flat_env_cfg(deploy_gains=True),
  play_env_cfg=unitree_g1_23dof_flat_env_cfg(play=True, deploy_gains=True),
  rl_cfg=unitree_g1_23dof_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Matched-budget, single-variable ablations of the training recipe (paper).
from . import ablations  # noqa: E402,F401
