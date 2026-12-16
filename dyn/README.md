# dyn/: the dynamics lab

Fast-ball dynamics on the lab's own arm, built for Jane + Hegemon lineage 13: a cup catch, a trap, paddle keep-up and a
wall rally, simulated in MuJoCo on the P4a station's left OpenYAM arm lifted onto a clean table. It holds the per-tick
reflex runtime (Python reflexes and compiled Rust reflexes behind one ABI), the trainer (behaviour cloning, DAgger,
evolution strategies / PPO on numpy, JAX or MJX backends), a ball tracker for perception, contact and mesh audits, and
the renderers that turned recorded attempts into video plates.

| Path | What it is |
|---|---|
| `runtime/` | `jldyn`: the tick host, the observation / command ABI, tasks, the tracker model, Python reflexes (`reflexes/`), the Rust crates (`crates/`, built by `build.sh` into `lib/jldyn_rs.abi3.so`) and their tests. See `runtime/README.md`. |
| `train/` | `dyntrain`: task specs, environments (`armenv`, `wallenv`, `keepupenv`, ...), the PPO / ES / DAgger trainer (`train_ppo.py`), calibration fits (`calib/`), the teacher (`teach/`), export, tools, a few small run summaries (`runs/`) and the GPU-box scripts (`box/`). See `train/README.md`. |
| `perception/` | synthetic-render ball tracker training and its evaluation summary. |
| `audit/` | contact and collision-mesh audits and the per-attempt sheets. |
| `demo/` | the scripted demo tasks, the batch runners and the plate renderers, with the batch result summaries in `demo/results/`. |

Paths are environment-driven, with defaults relative to this directory:

| Variable | Default | Used for |
|---|---|---|
| `DYN_ROOT` | this directory | locating the dyn sources |
| `JH_ROOT` | `dyn/work` (git-ignored) | scratch, recordings, render parts |
| `DYN_LAB_SCENE` | `$JH_ROOT/mujoco/build/4ef1f048297e/lab-p4a/build/mujoco/scene.xml` | the P4a station's MuJoCo scene; couplet-physical-ai/jane-hegemon's `sim/mujoco/build.sh` builds it |
| `DYN_PLATES` | `$JH_ROOT/plates` | rendered plates and their `MANIFEST.md` |
| `JH_RUNTIME`, `DYN_RTDEMO` | `dyn/runtime`, `dyn/runtime/jldyn/demo_a6c8c0e` | the runtime the demo and teacher scripts load |
| `JLDYN_SO` | `dyn/runtime/lib/jldyn_rs.abi3.so` | the compiled reflexes (`runtime/build.sh`) |
| `DYN_ENV` | unset | optional env file for an offline Rust toolchain + vendored registry |
| `JH_SSH_CONFIG`, `DYN_BOX_ENV`, `DYN_CKPT` | `~/.ssh/config`, unset, `dyn/ckpt` | the GPU-box scripts in `train/box/` |

Tests: `python -m pytest dyn/train/tests` runs anywhere. `dyn/runtime/tests` need the P4a station scene
(`DYN_LAB_SCENE`) and, for the compiled-reflex cases, `runtime/build.sh`; their bit-for-bit check against the
recorded demo batch (`test_cupcatch_reproduces_demo_batch_seeds_0_3`) expects MuJoCo 3.3.7, the version the batch
was recorded with (MuJoCo 4.x integrates differently and fails that one comparison).

Notes and specs cited as `research/L13/dynamics/*.md` are the L13 design notes of the original project; they are
not part of this repository. No joint, velocity, torque or workspace limit is added anywhere in the models (recorded
motor ceilings are reference data only).
