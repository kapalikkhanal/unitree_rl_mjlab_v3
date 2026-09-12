import torch
from tensordict import TensorDict
import src.tasks
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv
from src.tasks.common.mdp.symmetry import check_symmetry
for stage in ('Walk', 'Carry', 'Height', 'Deep', 'Rough-Walk', 'Rough-Carry', 'Rough-Height', 'Rough-Deep'):
    cfg = load_env_cfg('Unitree-G1-23Dof-Duet-Stability-' + stage)
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg=cfg, device='cuda:0')
    obs, _ = env.reset()
    assert obs['actor'].shape == (4, 71), obs['actor'].shape
    action = torch.zeros((4, 13), device='cuda:0')
    for _ in range(10):
        obs, reward, terminated, truncated, info = env.step(action)
        assert torch.isfinite(obs['actor']).all()
        assert torch.isfinite(reward).all()
    print(stage, obs['actor'].shape, check_symmetry(env, TensorDict(obs, batch_size=[4]), action), flush=True)
    env.close()
