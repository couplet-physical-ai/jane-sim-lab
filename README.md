# jane-sim-lab

The lab twin and episode harness that Jane ran in. Jane is the robot-learning agent of
[couplet-physical-ai/jane-hegemon](https://github.com/couplet-physical-ai/jane-hegemon): every lineage night it wrote
and tested its library against episodes in this lab, on the OpenYAM arm cell from
[couplet-physical-ai/openyam-bench](https://github.com/couplet-physical-ai/openyam-bench).

What is here:

- **The lab twin**: a 1:1 physics twin of a small materials lab as USD (`scenes/`, `assets/`): the room shell,
  benches and cabinets, furnaces, a balance, a thermal analyser, cartons of ceramic balls, crucibles and props, each
  with physics materials, articulations and behaviour scripts.
- **The robot cell and the controls layer** (`robots/`): the bimanual OpenYAM cell placed in the lab, the scripted
  lab routine (planner, executor, perception, the carton / balance / furnace / thermal phases) and the per-phase
  stages.
- **The episode harness** (`learning/`): scene randomization and chaos scenarios (`learning/chaos/v2`), the
  episode runner and referee (`learning/eval`), demonstration recording (`learning/data`), the Praxis and VLA
  policy clients (`learning/praxis`, `learning/vla`) and the run-time judges (`learning/novel`).
- **The dynamics lab** (`dyn/`): fast-ball tasks on the lab's arm in MuJoCo, a per-tick reflex runtime with Rust
  reflexes, the trainer and the tracker. See [dyn/README.md](dyn/README.md).

Two simulators:

- **NVIDIA Isaac Sim 6 (optional).** The twin was authored for Isaac Sim / PhysX (`robots/tools/serve_lab.py`
  serves the lab over the openyam-bench protocol; the asset behaviour scripts validate in Isaac Sim). Isaac Sim is
  not needed for anything else in this repository and is not included.
- **MuJoCo.** jane-hegemon's single-machine demo runs P4a episodes on MuJoCo through this repository: its
  `sim/mujoco/episode.py` runs `learning.eval.episode` unchanged against an in-process openyam-bench MuJoCo server,
  with the same per-episode USD stage (randomization and chaos) that the routine reads for its collision map. The
  MuJoCo station scene itself is built by jane-hegemon (`sim/mujoco/build.sh`).

## Layout

| Path | What it is |
|---|---|
| `scenes/lab/physical_ai_lab.usda` | the lab (room shell, equipment, anchors, lights; variantSets `room = clean`, `lighting = lab / showcase`) |
| `scenes/stage/physical_ai_lab_stage.usda` | the composed stage: `/World` with physics scene, lab, robots scope and cameras |
| `assets/equipment/<id>/` | functional equipment: `build_<id>.py` -> `<id>.usda`, `behavior_<id>.py`, README with sources |
| `assets/props/<id>/` | static props baked from the room |
| `robots/` | `openyam_cell.usda`, `lab_autonomy/` (controls layer), `config/`, `stages/`, `tools/`, `tests/` |
| `robots/vendor/openyam-bench` | git submodule: the OpenYAM arm models, the bench server and its MuJoCo backend |
| `learning/` | `chaos/`, `data/`, `eval/`, `novel/`, `praxis/`, `vla/` |
| `tools/` | `faithful_cook.py` / `cookcheck.py` (collision-cooking checks), `isaac/era2_particles/` |
| `dyn/` | the dynamics lab |
| `scripts/fetch_weights.sh` | downloads the ResNet-18 weights the hand judge uses (sha256-pinned) |

## Install

```bash
git clone --recursive https://github.com/couplet-physical-ai/jane-sim-lab.git
cd jane-sim-lab
# (an existing clone: git submodule update --init --recursive)

python3.12 -m venv .venv && . .venv/bin/activate
pip install -e ".[mujoco,test]"
# optional, CPU wheels of torch / torchvision (the judges in learning/novel, the dynamics trainer):
pip install -e ".[torch]" --extra-index-url https://download.pytorch.org/whl/cpu
bash scripts/fetch_weights.sh            # optional: ResNet-18 for learning/novel's hand judge

# the repository is used from source: put the root, the submodule and robots/ on PYTHONPATH
export PYTHONPATH=$PWD:$PWD/robots/vendor/openyam-bench:$PWD/robots
```

Headless rendering for MuJoCo needs OSMesa or EGL (Debian / Ubuntu: `apt-get install -y libosmesa6 libgl1
libglx-mesa0`, then `MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa`).

The submodule `robots/vendor/openyam-bench` must be checked out: the robot cell, the routine and most tests import
`openyam_bench` from it.

## Tests

```bash
bash dyn/runtime/build.sh                 # optional: the compiled dyn reflexes (cargo)
python -m pytest -q robots/tests learning tools dyn/train/tests
```

Tests that need Isaac Sim (`omni.*`, `isaacsim`, `pxr.PhysxSchema`) or a compiled dyn reflex skip without them.
Some tests are known to fail against this snapshot; CI deselects exactly these, with the reason next to each in
[.github/workflows/ci.yml](.github/workflows/ci.yml):

- `learning/vla/jev/test_mainline_t1t2.py::TestP4a` (7 of its 8 tests): expect a `_DEBUG_GT` hook in
  `lab_autonomy.transfer` that the lab revision Jane ran does not have.
- `robots/tests/test_physics_rate.py::WipeForce` (two tests): the fake PhysX contact header in the test predates
  the `type` field that `wipe_cover.py` reads.
- `learning/data/tests/test_seed_guard.py::test_recorders_use_it`: imports `learning.data.dagger`, which is not
  part of this subset.

`dyn/runtime/build.sh` builds the Rust reflexes (`dyn/runtime/lib/jldyn_rs.abi3.so`, needs cargo); with it,
`robots/tests/test_dyn_reflex.py` runs instead of skipping. `dyn/runtime/tests` also need the P4a station's MuJoCo
scene that jane-hegemon builds (`DYN_LAB_SCENE=<.../lab-p4a/build/mujoco/scene.xml>`), so CI runs only
`dyn/train/tests`; see [dyn/README.md](dyn/README.md).

## Licence

Apache-2.0 (see [LICENSE](LICENSE)), except the copies of the OpenYAM finger-pad hulls in
`robots/padpairs/openyam_padpairs.usda` (CERN-OHL-S-2.0, from anvil-gripper-hw) and an extract of the 2010 ADA
Standards (public domain). [NOTICE](NOTICE) and [REUSE.toml](REUSE.toml) have the details, the provenance of the
twin and the trademarks.
