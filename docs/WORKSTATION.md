# Workstation setup and fresh training

This is a fresh source snapshot, with one selected checkpoint for resuming training. It excludes experiment histories, TensorBoard logs, videos, old exports, IDE settings and compiled controller builds. Robot assets and runtime source are retained because task registration imports multiple robot definitions. Upstream code/license notices remain.

The selected checkpoint is `transfer/stability_walk_4500/model_4500.pt`; its original configs are alongside it. This is the trained 7 cm-clearance policy. Current source deliberately changes clearance to 10 cm, adds low-swing drag cost, and increases height-tracking weight. Resuming keeps learned weights, optimizer and normalization, but optimizes the revised objective.

## Install

Use a working NVIDIA driver and a GPU-compatible PyTorch build. The laptop used Python 3.13, torch 2.7.1+cu128, mjlab 1.2.0, MuJoCo and mujoco-warp 3.6.0, rsl-rl-lib 5.0.1, tyro 1.0.12. `setup.py` pins these simulator/RL versions; PyTorch installation below reproduces the laptop build. Verify device support on the workstation instead of assuming a newer GPU works with an older wheel.

```bash
git clone https://github.com/kapalikkhanal/unitree_rl_mjlab_v3.git
cd unitree_rl_mjlab_v3
conda create -n duet-v3 python=3.13 -y
conda activate duet-v3
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
python -c 'import torch, src; print(src.__file__); print(torch.cuda.get_device_name(0))'
python -m unittest discover -s tests
```

Run commands from the clone root using `python -m scripts.train` so an unrelated installed `src` package cannot be selected.

## Start walking from scratch (selected plan)

Start with the revised clearance/drag/height rewards from iteration zero. Checkpoint 4500 remains a comparison baseline; it is not loaded by this command. Starting fresh is a clean comparison, not a guarantee of better convergence. Once walking passes evaluation, resume the NEW walking checkpoint into Carry, then Height and Deep; do not restart weights at each stage.

```bash
python -m scripts.train Unitree-G1-23Dof-Duet-Stability-Walk \
  --env.scene.num-envs 4096 --agent.logger tensorboard \
  --agent.run-name walk_litter_scratch \
  --agent.resume False --agent.max-iterations 10000
```

This uses 0.75 m nominal height, a 0.10 m foot-clearance target, low-swing drag cost and height-tracking weight 3.0. Evaluate backward walking, height consistency and foot clearance before promoting to Carry.

## Optional alternative: resume the 4500 walking checkpoint

```bash
mkdir -p logs/rsl_rl/DUET_G1_23dof_stability/imported_walk4500
cp transfer/stability_walk_4500/model_4500.pt logs/rsl_rl/DUET_G1_23dof_stability/imported_walk4500/
python -m scripts.train Unitree-G1-23Dof-Duet-Stability-Walk \
  --env.scene.num-envs 4096 --agent.logger tensorboard \
  --agent.run-name walk_litter_clearance \
  --agent.resume True --agent.load-run imported_walk4500 \
  --agent.load-checkpoint model_4500.pt --agent.max-iterations 5500
```

`max-iterations` is additional iterations: this ends around iteration 10,000 (the installed runner's saved iteration is zero-based). Keep 4096 environments initially so PPO's batch size matches the laptop; a faster GPU does not require more environments. Resume from `.pt`, not `.onnx`: the ONNX file lacks optimizer/critic state. Only advance once forward, backward, idle height, foot lift and starts/stops pass evaluation.

Full stage and rough-terrain commands: [STABILITY_TRAINING.md](../src/tasks/duet/STABILITY_TRAINING.md). The rough stages retain the 71-observation actor contract; they are mild uneven-ground tasks, not a validated loose-litter model.

## Deployment

No policy ONNX is installed in this snapshot. Export the selected trained checkpoint and check it against the deployment YAML before controller use. The included G1-23DOF YAML is limited to the current fixed-height walking stage. C++ controller compilation additionally needs Unitree SDK2, DDS, Eigen, yaml-cpp, Boost, spdlog/fmt and the platform ONNX Runtime. Source fixes were compiled locally but are not hardware safety certification. Never activate the walking policy while suspended.

## Validation of this snapshot

Four CPU regression tests and finite-observation/reward/symmetry smoke checks for all eight flat/rough stage variants passed. The installed walking ONNX passed all 19 deployment-contract checks after command-limit correction. The rough heightfield checks emitted MuJoCo CCD-iteration warnings even at 500 iterations: treat rough-terrain contact accuracy/performance as unresolved and inspect it before a long rough run. These short checks do not establish gait quality. The fresh flat walking run is the immediate training target.
