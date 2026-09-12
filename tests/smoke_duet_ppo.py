from dataclasses import asdict
import src.tasks
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
for label in ('Walk', 'Carry'):
    task = 'Unitree-G1-23Dof-Duet-Stability-' + label
    cfg = load_env_cfg(task)
    cfg.scene.num_envs = 4
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device='cuda:0'))
    agent = load_rl_cfg(task)
    agent.logger = 'tensorboard'
    runner = load_runner_cls(task)(env, asdict(agent), '/tmp/duet-ppo-' + label, 'cuda:0')
    if label == 'Carry':
        runner.load('/tmp/duet-ppo-Walk/model_0.pt')
        assert env.unwrapped.common_step_counter == 24
    runner.learn(num_learning_iterations=1, init_at_random_ep_len=False)
    print('PPO and export passed:', label, flush=True)
    env.close()
