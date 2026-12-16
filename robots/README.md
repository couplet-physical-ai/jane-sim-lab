# robots/: the OpenYAM cell in the lab twin

The controls layer and the robot cell that Jane's episodes ran on (the scripted lab routine is also the teacher for
recorded demonstrations).

- `openyam_cell.usda`: the bimanual OpenYAM cell placed in the lab. The arm models come from `vendor/openyam-bench`
  (a git submodule: clone this repository with `--recursive`).
- `lab_autonomy/`: the controls layer: planner, executor, collision and capacity checks, perception, the dual-arm
  API and the lab phases (carton, balance, furnace load / unload, thermal, transfer).
- `config/`: per-phase parameters (`lab_*.yaml`, `arm_give.json`).
- `stages/`: per-phase USD stages and their JSON specs.
- `tools/`: `serve_lab.py` (the lab bench server; needs NVIDIA Isaac Sim), `build_lab_stage.py`, `give_lab/`,
  `particle_warm.py`.
- `padpairs/`: collision-pair filters for the OpenYAM gripper pads.
- `docs/`: `actuators.md` (motor data used by the models), `contact.md` (grip and contact physics notes).
- `tests/`: unit tests; the ones that need Isaac Sim skip without it.
