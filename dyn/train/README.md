# dyn/train: the learned loop for the dynamics ladder (R1 stop a rolling ball, R2 catch)

Owner: worker jh-l13-dyn-train. Design, cost and results: `research/L13/dynamics/training-loop.md`.

## Layout

| path | what |
|---|---|
| `dyntrain/spec.py` | rung specs (R1 trap / zone, R2 catch / bounce-catch), physics rate (2 kHz), `contact_mode` (native / event) |
| `dyntrain/scene.py` | the MJCF: Cartesian-stage stand-in robot (no limits, D103), ball, explicit contact pairs spanning >= 8 / 16 solver steps (sim-fidelity.md) |
| `dyntrain/task.py` | ONE task definition, backend-neutral (`xp` = numpy or jax.numpy): launcher, DR draws, tracker model (noise, latency, dropout), observation, judge predicate (attempt credit), reward |
| `dyntrain/vecenv.py` | vectorized env on a physics backend (`cpu` = MuJoCo threads, `mjx` = MJX physics with the task logic on the host); `expert_r1` scripted teacher |
| `dyntrain/jaxenv.py` | the whole env step jitted on the device (MJX + task.py under jax): backend `jax` |
| `dyntrain/backends/` | CPU MuJoCo (mujoco.rollout) and MJX physics backends |
| `dyntrain/ppo.py` | PPO (GAE, obs normalization with a 0.01 std floor), unbiased evaluator, checkpoints every 5 min (`--resume`) |
| `dyntrain/es.py` | antithetic ES fine-tune in parameter space (smooth deterministic rollouts) |
| `dyntrain/event_law.py` | event-driven ball impact law (selectable; not for counted R4+ policies before the overseer ruling) |
| `train_ppo.py` | train + evaluate (trained / zero / scripted expert / warm start) -> `runs/<name>/` |
| `bench_mjx.py`, `tools/bench_jaxenv.py`, `tools/bench_variants.py`, `tools/backend_agree.py` | throughput and CPU-vs-MJX agreement |
| `dyntrain/armenv.py` | R1 on the recorded 6-joint lab arm (demo's MJCF lift, mounted blocker, DLS IK, torque peaks vs recorded ceilings, never enforced): backend `arm` |
| `tools/eval_policy.py` | eval cards for a saved run: `--latencies 0,0.005,0.01,0.02` (action latency), `--phys_hz 7680` (judge rate), `--backend cpu|jax|arm` |
| `export/r1_runtime.py` | a trained R1 arm policy as a dyn/runtime reflex (ABI v1) + the R1 world as a runtime task; deadline mode batches |
| `calib/friction_fit.py` | judge friction calibration: fit (mu, solreffriction) of the 1 ms judge contact to the rigid Coulomb map, held-out gate G3 |
| `tests/test_event_law.py` | event law = sim-fidelity's map; rate independence 240-2000 Hz |
| `box/install_gpu.sh`, `box/pull_ckpt.sh` | GPU box install; devbox pull of run dirs every 5 min (spot safety) |

## Run it

Devbox (CPU only, <= 4 cores, nice 15, <= 10 min, under timeout):

```
source <venv>/bin/activate          # numpy, mujoco, torch (CPU), jax optional
cd dyn/train
timeout 600 nice -n 15 python tools/eval_expert.py r1-trap 32           # scripted expert vs zero policy
timeout 600 nice -n 15 python train_ppo.py --family r1-trap --algo es --minutes 5 --n 64 --threads 3 \
    --hidden 128,128 --bc_steps 6400 --dagger_rounds 3 --es_P 4 --es_R 8 --eval_attempts 320 --eval_n 64
timeout 120 nice -n 15 python tests/test_event_law.py
cd ../perception && timeout 600 nice -n 15 python train_tracker.py --minutes 7 --threads 3 --name cpu-smoke
```

GPU box (actuator-1, or any 1 x L40S box with the NVIDIA CUDA 12 AMI):

```
# install (one time, ~5 min): torch cu128, mujoco, mujoco-mjx, jax[cuda12]
scp box/install_gpu.sh <box>:dyn-train/install.sh && ssh <box> 'cd ~/dyn-train && timeout 2400 bash install.sh'
rsync -az --exclude runs dyn/train dyn/perception <box>:dyn-train/dyn/
# keep the Era-2 idle sweep off the box while you work: a live pid in ~/.jane-hegemon/jobs/<name>.pid
ssh <box> 'mkdir -p ~/.jane-hegemon/jobs; setsid nohup timeout 14400 sleep 14400 >/dev/null 2>&1 < /dev/null & echo $! > ~/.jane-hegemon/jobs/jh-l13-dyn-train.pid'
# throughput (measured: R1 1.07e5 env-steps/s physics-only at 16k envs; full jitted env 6.9e4 at 32k envs)
ssh <box> 'cd ~/dyn-train/dyn/train && timeout 900 ../../venv/bin/python bench_mjx.py --family r1-trap --bench_n 4096,16384,32768'
ssh <box> 'cd ~/dyn-train/dyn/train && timeout 1500 ../../venv/bin/python tools/bench_jaxenv.py --family r1-trap --ns 16384,32768'
# R1: DAgger warm start from the scripted expert + ES fine-tune, CPU MuJoCo on the box cores (3 seeds x 8 threads)
ssh <box> 'cd ~/dyn-train/dyn/train && for s in 0 1 2; do setsid nohup timeout 2100 ../../venv/bin/python train_ppo.py \
    --family r1-trap --algo es --backend cpu --minutes 20 --n 512 --threads 8 --hidden 128,128 --seed $s \
    --bc_steps 102400 --dagger_rounds 4 --es_P 32 --es_R 8 --eval_attempts 1280 --eval_n 256 \
    --name r1-trap-dagger-es-s$s > ~/dyn-train/logs/r1_es_s$s.log 2>&1 < /dev/null & done'
# the same on the jitted env (one GPU box, 4 vCPU is enough): add --backend jax and a larger --n
# spot boxes: checkpoints every 5 min in runs/<name>/ckpt.pt; after a reclaim rerun the same command with --resume
nohup timeout 19000 box/pull_ckpt.sh 18000 &      # on the workstation: pulls runs/ to $DYN_CKPT (default dyn/ckpt)/<box>/
```

## New flags (jh-l13-dyn-train2)

`train_ppo.py --history 24 --est_window 0.3 --act_delay 0,0.02 --eval_latencies 0,0.005,0.01,0.02 --backend arm|jax|cpu`.
The arm backend needs `DYN_LAB_SCENE=<lab scene.xml>` on a box (the P4a station build `mujoco/build/4ef1f048297e/lab-p4a/build/mujoco/` that jane-hegemon's `sim/mujoco/build.sh` makes)
and `dyn/demo/scene.py`. Budget a job's `timeout` for DAgger + ES + ALL eval cards (two runs lost their cards to their own timeout).

## What is known not to work (and why), so nobody repeats it

- PPO with per-step Gaussian action noise on R1: the task needs the blocker STILL for 1 s; action noise of sd 0.05
  already drops the scripted expert from 0.64 to 0.20 credit. PPO collapsed from a 0.30 warm start to ~0.02 even with
  the policy frozen during a critic warm-up (so the rollouts' noise, not the gradient, did it). Use ES (parameter
  noise) or temporally correlated exploration.
- Reward v1 (negative per-step terms) taught "end the attempt early"; v2 (proximity bonus) taught "chase the ball".
  v3 (terminal outcome dominates, a capped slow-ball-in-region term) is current.
- Obs normalization without a std floor turned constant features' micro-jitter into +-10 inputs.
- Counting the first N attempts across many envs over-counts quick wins (zero policy read 0.69 instead of 0.10);
  `ppo.evaluate` takes each env's first m attempts.
- MJX ignores MuJoCo's ellipsoid fluid model: with air on, `jaxenv.py` applies drag + Magnus as a body force (named
  stand-in); the R2 CPU / MJX-backend pair differs until both use the same force.
- ES after a good DAgger student: it did not add on R1 (stand-in 60 min: +0.00; arm: -0.11 on one seed). Gate any
  fine-tune on beating its warm start.
- MuJoCo's ellipsoid fluid model on a spinning sphere adds +0.5 rho V (v x w) (an added-mass term) on top of Magnus:
  at Magnus 0.3 a topspin ball was pushed UP. scene.py uses 0.65 (net +0.15 rho V (w x v)); jaxenv applies the same force
  with the spin rotated to the world frame (free-joint angular velocity is body-frame).
- A NumPy reflex with BLAS thread pools: p99 59 ms per tick on a loaded host. Pin OPENBLAS_NUM_THREADS=1.
