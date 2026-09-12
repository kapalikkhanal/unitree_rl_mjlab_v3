# Unitree G1 DUET stability training v3

Staged walking, arm/payload robustness, height control and mild rough-terrain training for G1-23DOF.

**Start here: [workstation installation and fresh-training commands](docs/WORKSTATION.md).**

[Training stages and review](src/tasks/duet/STABILITY_TRAINING.md) describe the learning plan, measured limitations and deployment requirements. The selected walking checkpoint at iteration 4500 is included under `transfer/` as a comparison baseline and optional resume point; no ONNX is installed for hardware use. Current source restores a 10 cm foot-clearance reward target, adds low-swing drag cost and strengthens height tracking.

This is a fresh source snapshot, not an archive of experiments. Training data/logs, videos, old policy exports, IDE files and build outputs are excluded. Robot assets and task source are retained for registration compatibility. Original attribution: [upstream README](doc/UPSTREAM_README.md) and [license](LICENCE).

Software checks do not certify hardware safety or operation on loose poultry litter. Do not activate the walking policy while suspended.
