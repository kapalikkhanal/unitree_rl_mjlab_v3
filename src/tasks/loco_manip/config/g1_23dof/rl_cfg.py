"""RL configuration for Unitree G1-23DOF loco-manipulation task."""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def unitree_g1_23dof_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for Unitree G1-23DOF velocity task."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      # 0.004 is the RESUME/fine-tune value. The v7 run showed slow entropy
      # inflation after the curricula froze at 8k (entropy 3.3 -> 4.5, action
      # std 0.33 -> 0.36 by 11.3k, with reward drifting 76 -> 72 and yaw
      # tracking eroding): the constant 0.01 bonus keeps pumping noise into a
      # converged policy. Use 0.01 for from-scratch runs (early exploration),
      # then drop to 0.004 when resuming past the curriculum freeze.
      entropy_coef=0.004,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="LocoManip_G1_23dof",
    # Finer checkpointing: with curricula saturating at ~8k iterations, the
    # best deployable checkpoint is found by scanning the 8k-20k band.
    save_interval=500,
    num_steps_per_env=24,
    # v7 targets a 20k-iteration run: curricula are stretched to saturate at
    # ~8k, leaving ~12k iterations of training on the FULL task distribution
    # (the previous config saturated at ~4-5k and then jumped to 2 m/s
    # commands, which is when checkpoints started degrading).
    max_iterations=20001,
  )
