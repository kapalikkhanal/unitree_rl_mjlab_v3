# Stability training from scratch

Use only `/home/rbbist.lab/unitree_rl_mjlab_working`. The named existing checkpoint is a reference, not the initialization for this plan. This review used current source, not Git history or old experiments. The settings below are testable starting hypotheses, not demonstrated improvements from a completed training run.

## Findings in current source

- Difficulty was concurrent: arm amplitude and squat depth increase from iteration zero; hand/torso mass randomization and pushes already run at full configured strength. There is no isolated nominal walking foundation.
- Arm targets change every 50 steps (1 second), but walking scales interpolation to 15%. A walking arm traverses only about 15% of the remaining distance before another target is selected. This under-samples sustained extended carrying poses. New stages use 8-second targets and a 0.7 rad/s target rate, reaching and holding them, with exact gamepad carrying anchors.
- Height commands jump in training but ramp at 0.4 m/s in deployment. New stages ramp and suppress twist during commanded rise from below the walking band. This is a command interlock, not a measured-height/contact safety interlock. The existing deployment controller still needs the corresponding stand-before-walk sequencing before these policies are deployed.
- The actor sees current joint positions/velocities but no measured translation, position error, payload estimate, contact, or observation history. The large position-anchor reward asks it to correct an error it cannot directly observe. It may discourage drift, but cannot guarantee world-position hold. New stages reduce its dominance; robust precision holding may ultimately need an estimator/history and a coordinated new deployment observation contract.
- Very tight lateral posture tolerances can oppose useful balance corrections. New settings modestly relax hip/ankle roll, increase torso-rate damping and action smoothness, and restore clearance to 10 cm after the 4500-checkpoint review showed low foot lift. A swing-foot drag penalty discourages translating before lifting; height-tracking weight is now 3.0 instead of 2.0. These require gait evaluation; excessive smoothing can impair recovery.
- Increased entropy does not itself establish better deterministic hardware behavior. More iterations optimize the same objective and can plateau or degrade. A plateau at 18k PPO iterations is not inherently suspicious.
- **Deployment defect fixed:** the compact 23-joint stiffness/damping arrays were written at SDK indices 0..22 instead of the non-contiguous `joint_ids_map`. Some right-arm motors retained FixStand gains. Also fixed return-to-default arm gains after external control and initialized arm ramps from measured joint angles on every entry.
- The deployment arm stream permits 20 rad/s and externally supplied gains/torques; this is outside the new 0.7 rad/s training envelope. These must be bounded and validated before carrying tests. The mapping fix alone does not validate that interface.
- `python scripts/train.py` selected a different installed `src` package on this machine. Use module invocation from this root. Existing CMake cache also points at another repository: use a fresh build directory.

## Stages and promotion

| Task suffix | Additional PPO iterations | Height (m) | Added hand mass, per hand |
|---|---:|---|---|
| Walk | 10,000 | 0.75 | fixed 0.25 kg accessory allowance |
| Carry | 8,000 | 0.75 | 0.25–0.75 kg |
| Height | 10,000 | 0.45–0.75; walking >=0.60 | 0.25–1.75 kg |
| Deep | 12,000 | 0.25–0.75; walking >=0.60 | 0.25–1.75 kg |

All four share 71 actor observations, 13 actions, robot model, gains and action scales. Later stages resume weights, optimizer and normalizers. Distributions are stage-specific, not keyed to the restored global step counter. Half the height samples remain nominal (now 0.75 m). Walking and turning rewards remain active in EVERY stage. In Height/Deep, each twist resample chooses standing with probability 50%; the other samples request walking/turning, with walking heights restricted to 0.60–0.75 m. Deep-to-standing transitions temporarily suppress walking until the height command has risen to the walking band, so actual walking time can be less than 50%. This is mixed-task continued training, not height-only fine-tuning. Resuming preserves the starting skills but does not mathematically prevent forgetting; the mixed samples and regression evaluations are the safeguards. Default arm anchors are retained. Later stages use modest pushes; stage 1 has none. The 0.25 kg accessory allowance is inherited from the current config and must be checked against actual hand/camera hardware.

Cargo coverage reaches 3 kg total above the assumed accessories in Height/Deep. Added independent hand masses approximate load, **not a rigid two-handed box**: box inertia, grasp constraints, slipping, contact and unequal sharing are not validated. Start unloaded, then 1, 2, 3 kg. Arbitrary arm poses/payloads are not physically feasible; a corrective step is preferable to forbidding movement until the robot falls.

Do not promote solely at the iteration count. Evaluate deterministic checkpoints on separate seeds at zero command, forward/backward/lateral walking, turns, starts/stops, both exact carrying poses, and height transitions. Suggested initial gates: no falls in 100 twenty-second trials per condition; idle displacement p95 below 5 cm over 20 seconds; walking planar speed RMS error below 0.10 m/s; nominal roll/pitch RMS below 3 degrees; height error below 3 cm after settling; no sustained joint-limit contact or torque saturation. These are proposed acceptance targets, not measured results or safety certification. Inspect action-rate, contact slip and videos too. Retest all earlier-stage conditions after every promotion. A 20-second test does not establish long-term drift performance: add minute-long standing/carrying trials before hardware use.

If Walk fails, fix it before Carry. If later stages regress, extend/reduce that stage rather than forcing a 40k finish. Try 50k only if held-out metrics continue improving. Each PPO iteration collects 24 policy steps per environment: 18k iterations is 432,000 steps per environment, and with 4096 environments about 1.77 billion transitions. Iterations and environment steps are different units.

0.25 m is a conservative initial deep target, not a proven kinematic optimum. Validate joint margins, self/ground contact, balance and reaching geometry before trying 0.22 then 0.20/0.18. Pelvis height alone does not establish hand reach to the floor. No promise of factory gait is possible from this reward config; naturalness may eventually require a reference gait/motion prior.

## Commands

Run from this repository, in the environment with mjlab installed:

```bash
cd /home/rbbist.lab/unitree_rl_mjlab_working
python -m scripts.train Unitree-G1-23Dof-Duet-Stability-Walk \
  --env.scene.num-envs 4096 --agent.logger tensorboard \
  --agent.run-name stability_walk --agent.max-iterations 10000
```

Select and evaluate a checkpoint before each next command. Replace `RUN_WALK`, `RUN_CARRY`, `RUN_HEIGHT` with exact directory names under `logs/rsl_rl/DUET_G1_23dof_stability`, and each checkpoint name with the selected file. Do not use the old model_18000.pt. The final checkpoint of a 10,000-iteration fresh run is normally `model_9999.pt`; inspect filenames instead of assuming multiples of 10000.

```bash
python -m scripts.train Unitree-G1-23Dof-Duet-Stability-Carry \
  --env.scene.num-envs 4096 --agent.logger tensorboard \
  --agent.run-name stability_carry --agent.resume True \
  --agent.load-run RUN_WALK --agent.load-checkpoint model_9999.pt \
  --agent.max-iterations 8000

python -m scripts.train Unitree-G1-23Dof-Duet-Stability-Height \
  --env.scene.num-envs 4096 --agent.logger tensorboard \
  --agent.run-name stability_height --agent.resume True \
  --agent.load-run RUN_CARRY --agent.load-checkpoint SELECTED_CARRY.pt \
  --agent.max-iterations 10000

python -m scripts.train Unitree-G1-23Dof-Duet-Stability-Deep \
  --env.scene.num-envs 4096 --agent.logger tensorboard \
  --agent.run-name stability_deep --agent.resume True \
  --agent.load-run RUN_HEIGHT --agent.load-checkpoint SELECTED_HEIGHT.pt \
  --agent.max-iterations 12000

python -m scripts.play Unitree-G1-23Dof-Duet-Stability-Walk \
  --checkpoint-file /absolute/path/to/selected/model.pt --num-envs 1
```

On resume, `max-iterations` means **additional** iterations in this installed runner. Use the matching task suffix for playback. Stage-specific play configs retain randomized load/arms; a viewer run is not a controlled evaluation. No new trained policy is installed by these changes.

## Suspended robot and deployment

**Requirement 5 remains unvalidated and is not solved by this training plan.** A supported suspended IMU can report gravity just like a standing robot. The existing policy/controller has no verified support detector, and the controller runs the policy as soon as Velocity is entered. It can chase an impossible pelvis-to-feet height and continue stepping in air. Reward penalties cannot reliably prevent this out-of-distribution behavior.

Keep Velocity disabled while hanging; use the intended damped/passive commissioning state. A complete controller solution needs a verified contact/support estimate or explicit external support interlock, a latched loss-of-support transition to an appropriate damped state, and a deliberate grounded re-arm sequence. Do not automatically resume on an unvalidated contact flag. Contact sensing availability and payload/current calibration on this specific hardware were not established here. Also validate policy-thread/output synchronization, stale/non-finite command handling, lower-body target/torque bounds and startup blending. None of these can be certified with an offline config edit.

Existing deployment YAML/ONNX still belong to the existing policy, not these new tasks. New stage policies require matching exports, command limits (x -0.3..0.6, y +/-0.25, yaw +/-0.5), height range, arm-rate limits and stand-before-walk sequencing. Do not copy a stage policy into the old controller directory and run it unchanged.

Fresh controller build (avoids the copied cache and conda/system fmt mismatch):

```bash
cmake -S deploy/robots/g1_23dof -B /tmp/duet-g1-build \
  -Dfmt_DIR=/usr/lib/x86_64-linux-gnu/cmake/fmt
cmake --build /tmp/duet-g1-build -j2
```

## Supporting references

[HOMIE](https://github.com/InternRobotics/Homie/blob/main/README.md) uses upper-body pose curriculum, height tracking and symmetry. Those mechanisms are already represented here; they do not establish that this exact configuration or payload model will be stable. [Real-world humanoid locomotion with reinforcement learning](https://hybrid-robotics.berkeley.edu/publications/ScienceRobotics2024_Learning_Humanoid_Locomotion.pdf) reports combining dynamics, terrain and delay randomization for transfer. The specific four-stage budgets and weights above are engineering proposals based on this code review, not values prescribed by those papers.

## Validation performed

- Three CPU regression tests passed: arm rate/reach/hold, height slew/reset/interlock, and restoration of requested twist after inhibition.
- All four stages initialized on GPU with four environments and completed ten simulation steps each with finite observations/rewards, 71 actor observations and 13 actions. Actor/critic/action mirror round-trip error was zero.
- One PPO update and ONNX export passed for Walk; loading that checkpoint into Carry restored the environment step counter, and another PPO update/export passed.
- G1 controller compiled and linked successfully in `/tmp/duet-g1-build` using system fmt. It was not run on hardware.
- These checks establish software integration only, not learned gait quality, payload stability or safety. Full training was not launched.

Reproduce from this repository:

```bash
python -m unittest discover -s tests
PYTHONPATH="$PWD" python tests/smoke_duet_stability.py
PYTHONPATH="$PWD" python tests/smoke_duet_ppo.py
```

The GPU smoke scripts use four environments; the PPO check writes only to `/tmp/duet-ppo-Walk` and `/tmp/duet-ppo-Carry`.


## Rough-terrain stages (0.75 m nominal height)

The new `Unitree-G1-23Dof-Duet-Stability-Rough-{Walk,Carry,Height,Deep}` tasks use the same stage settings, rewards, arm/payload distributions and actor/critic layouts as flat. They do not add a height scanner: these are blind rough-terrain policies, keeping 71 actor observations and 13 actions and allowing flat checkpoint transfer, including the critic and normalizers. Existing non-stability `Duet-Rough` tasks are separate and have different observations.

Terrain allocation: 50% flat tiles, 20% ascending slopes, 20% descending slopes, 10% uneven heightfields. Slopes progress up to gradient 0.10 (about 5.7 degrees); uneven height samples are bounded by +/-2 cm. Training starts at terrain level zero and uses distance-based terrain progression on episode reset. This is a mild uneven-ground starting configuration, not a stair-climbing policy. Flat tiles retain level-ground practice. Deep crouches on uneven terrain still need validation: the height reward references the lower foot, not a terrain-normal clearance estimate.

After flat succeeds, preferably resume the flat checkpoint into the MATCHING rough stage. For example, after flat Deep passes its evaluations:

```bash
python -m scripts.train Unitree-G1-23Dof-Duet-Stability-Rough-Deep \
  --env.scene.num-envs 4096 --agent.logger tensorboard \
  --agent.run-name stability_rough_deep --agent.resume True \
  --agent.load-run RUN_FLAT_DEEP --agent.load-checkpoint SELECTED_DEEP.pt \
  --agent.max-iterations 12000
```

Replace the run/checkpoint placeholders with actual names. The shared experiment directory is `logs/rsl_rl/DUET_G1_23dof_stability`. This continues mixed walking/carrying/height practice while adding terrain variation; returning a completed Deep policy to Rough-Walk would remove height practice and risk forgetting it. Check compatibility before resuming any older 0.73 m run; all newly configured stability tasks now use 0.75 m.

For a separate rough run from scratch:

```bash
python -m scripts.train Unitree-G1-23Dof-Duet-Stability-Rough-Walk \
  --env.scene.num-envs 4096 --agent.logger tensorboard \
  --agent.run-name stability_rough_walk --agent.max-iterations 10000
```

Then use the Carry, Height and Deep resume commands above with `Stability-Rough-` instead of `Stability-` in the task IDs, corresponding `stability_rough_*` run names, and selected rough checkpoints. Keep the same 8k/10k/12k additional budgets and evaluate all earlier skills on both flat and rough terrain. Play uses generated terrain without progression, rather than always showing the easiest level.

Only the new stability tasks were raised to 0.75 m. The old checkpoint's task/deployment files retain their original contract; the new policy's eventual deployment must use its exported 0.75 m height limit and nominal command. The robot reset pose was not raised in world coordinates: command height and initial root position are different quantities, and raising the latter blindly would drop the feet onto the ground.


## Review of walking checkpoint 4500 (2026-09-12)

Run: `2026-09-11_20-43-08_stability_walk`. TensorBoard data extends to iteration 4520. Comparing averages at iterations 500–999 versus 4000–4500: episode length 980.9 -> 999.5 / 1000; mean reward 105.6 -> 119.0; logged planar tracking error 0.290 -> 0.179; logged yaw error 0.484 -> 0.248; slip velocity metric 0.0445 -> 0.0215 m/s. Idle drift metric worsened 0.0440 -> 0.0530 m. These are training aggregates, not a directional hardware test or a per-episode fall percentage.

A short deterministic simulation of model_4500 used eight environments per command, 20 seconds, measurements after the first four seconds, and the stage's randomized dynamics. Mean reward-defined pelvis height was 0.7508 m at rest, 0.7911 m at +0.3 m/s, 0.7660 m at -0.2 m/s and 0.7632 m at -0.3 m/s. Actual mean backward speeds were -0.1405 and -0.2388 m/s. There were no resets; this does not establish transition/recovery reliability or hardware safety. The -0.5 m/s probe was deliberately outside the trained range and is not a supported operating command. Results: `docs/walk4500_directional_eval.json`.

Both idle and walking target height were 0.75 m in the saved training config. The rise is a learned tracking error, not a different commanded height. The original lower-foot height reference was already retained. The copied deployment YAML permitted height 0.18–0.75 m, backward speed -0.5, lateral +/-0.5 and yaw +/-1.0, exceeding the walking stage's training. It is now paired with the installed walking ONNX: height fixed at 0.75, x -0.3..0.5, y +/-0.25, yaw +/-0.5. All 19 ONNX contract checks pass. Stage-specific exports must replace these limits when changing policies.

The selected plan is now a fresh Walk run with the revised rewards, retaining checkpoint 4500 as a comparison baseline. Resume the newly trained walking checkpoint into subsequent stages. Continuing from 4500 remains an optional alternative, with a changed objective and a distinct run name. Restored foot clearance is a reward target, not a guarantee that the toe clears 10 cm. Rough terrain uses the lower foot as a height reference for clearance/drag, avoiding an absolute-world-height penalty, but it is not a terrain-under-the-swing-foot estimate. Loose poultry litter is not modeled by rigid heightfields; raised stepping alone cannot establish litter performance. Do not advance to Carry solely because iteration 10,000 was reached. Repeat backward starts/stops and speed tracking tests.
