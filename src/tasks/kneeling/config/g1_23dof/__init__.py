from mjlab.tasks.registry import register_mjlab_task

from mjlab.rl.runner import MjlabOnPolicyRunner

from .env_cfgs import unitree_g1_23dof_left_kneel_env_cfg
from .rl_cfg import unitree_g1_23dof_left_kneel_ppo_runner_cfg


register_mjlab_task(
    task_id="Unitree-G1-23Dof-LeftKneel-RewardOnly",
    env_cfg=unitree_g1_23dof_left_kneel_env_cfg(),
    play_env_cfg=unitree_g1_23dof_left_kneel_env_cfg(play=True),
    rl_cfg=unitree_g1_23dof_left_kneel_ppo_runner_cfg(),
    runner_cls=MjlabOnPolicyRunner,
)
