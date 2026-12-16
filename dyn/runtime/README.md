# dyn/runtime: the per-tick reflex runtime v0 (P-3)

Spec and status: `research/L13/dynamics/runtime.md`. Python 3.12 + mujoco 3.3.7 venv
(any venv with mujoco + numpy works).

## Put a controller on it (demo / trainer workers)

1. Write a reflex: a class with `reset(episode_seed)` and `tick(obs, cmd) -> int` (see `reflexes/cupcatch.py`,
   `reflexes/aim.py`). Read only the observation (`jldyn.abi`: `O_T`, `O_Q`, `O_DQ`, `abi.samples(obs)` = this
   tick's tracker samples, a VIEW of the reused buffer: copy what you keep). Write `cmd[C_Q:6]`, `cmd[C_DQ:6]`,
   `cmd[C_TAU:6]` (servo law tau = kp (q - q_meas) + kv (dq - dq_meas) + tau_ff). Return 0 (new), 1 (hold), < 0
   (error, held). Keep all state on the instance; clear it in `reset`.
2. Write a task (the world side + judge): `reset(seed, dt) -> (m, d)`, `start_command()`, `ball_pos()`,
   `pre_step(step, t)`, `post_step(step, t)`, `result()`, `n_steps`, `gripper_state()`, `fill_extra(obs)`
   (see `jldyn/tasks/catch_cup.py`). The lab arm's first 6 actuators must be the position actuators.
3. Run: `Host(task, reflex, RunConfig(physics_hz=4800, tick_hz=240|480, tracker=PROFILES["nominal"])).run(seed)`.
   Result = the task's result + `ticks` (p50 / p99 / max us, budget, overruns, missed, holds, errors).
   Options: `mode="deadline"` (an overrun is a missed tick), `drop_p` (seeded missed ticks), `action_latency_s`,
   `log_cmds`, `log_obs` (replay).

Batch: `timeout 1200 nice -n 15 $PY run_catch.py --profile demo|p3-240|p3-480 [--n 100] [--latency 0.02]`.

## Compiled path

`timeout 1200 nice -n 15 bash build.sh` builds `crates/` with cargo (pyo3 0.30.1 abi3-py310 + numpy 0.30, as Jane's `jl-py`; set
`DYN_ENV=<env file>` to build offline with a staged toolchain and vendored registry) and installs
`lib/jldyn_rs.abi3.so`: `jldyn.compiled.load("aim", cfg, via="pyo3"|"c")`. Crates: `jl-dyn-abi` (layout + `Reflex`
trait), `jl-dyn-core` (bounce, estimator, predictor, planner, stroke, tracker), `jl-dyn-examples` (lab example reflexes), `jl-dyn-py` (loaders).

## Tests

`timeout 900 nice -n 15 $PY -m pytest -q tests/` (16 tests, ~40 s) and the crates' `cargo test` (in build.sh).
