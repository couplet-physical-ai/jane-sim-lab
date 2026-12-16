"""The reflex ABI v1 (research/L13/dynamics/runtime.md section 2): flat f64 observation / command buffers with fixed
offsets, the Python `Reflex` base class, and the two compiled loaders (pyo3 abi3 class, C ABI via ctypes).

Every path calls `tick(obs, cmd) -> status` on host-owned buffers that are reused every tick.
"""
from __future__ import annotations

import ctypes
import json
from pathlib import Path

import numpy as np

JL_DYN_ABI = 1
NJ = 6
MAX_SAMPLES = 16
SAMPLE_W = 6   # t_capture, t_arrive, x, y, z, sigma

# observation offsets
O_ABI, O_TICK, O_T, O_PERIOD, O_LAST_APPLIED, O_NSAMP = 0, 1, 2, 3, 4, 5
O_Q, O_DQ, O_TAU = 6, 12, 18
O_GRIP_Q, O_GRIP_DQ = 24, 25
O_FT = 26
O_CUE, N_CUE = 32, 8
O_SAMPLES = 40
OBS_LEN = O_SAMPLES + MAX_SAMPLES * SAMPLE_W   # 136

# command offsets
C_Q, C_DQ, C_TAU, C_GRIP_Q, C_GRIP_TAU = 0, 6, 12, 18, 19
CMD_LEN = 20

ST_NEW, ST_HOLD = 0, 1   # < 0: error (held)


def new_obs() -> np.ndarray:
    o = np.zeros(OBS_LEN)
    o[O_ABI] = JL_DYN_ABI
    o[O_FT:O_FT + 6] = np.nan
    return o


def new_cmd() -> np.ndarray:
    return np.zeros(CMD_LEN)


def samples(obs: np.ndarray) -> np.ndarray:
    """View (n, 6) of this tick's delivered samples: t_capture, t_arrive, x, y, z, sigma."""
    n = int(obs[O_NSAMP])
    return obs[O_SAMPLES:O_SAMPLES + n * SAMPLE_W].reshape(n, SAMPLE_W)


class Reflex:
    """Python reference reflex. Subclasses own all their state; `tick` writes `cmd` in place and returns a status."""

    name = "py-reflex@0"

    def __init__(self, config: dict):
        self.config = config

    def reset(self, episode_seed: int) -> None:
        pass

    def tick(self, obs: np.ndarray, cmd: np.ndarray) -> int:
        raise NotImplementedError

    def abi_version(self) -> int:
        return JL_DYN_ABI


class PyO3Reflex:
    """A compiled reflex exposed as a pyo3 abi3 class `Reflex(config_json)` with reset(seed), tick(obs, cmd) -> int
    (numpy f64 buffers, written in place, zero copy)."""

    def __init__(self, module, kind: str, config: dict):
        self._r = module.Reflex(kind, json.dumps(config))
        if int(module.abi_version()) != JL_DYN_ABI:
            raise RuntimeError(f"crate ABI {module.abi_version()} != host ABI {JL_DYN_ABI}")
        self.name = self._r.name()
        self.tick = self._r.tick          # bound method: no Python-level wrapper on the hot path

    def reset(self, episode_seed: int) -> None:
        self._r.reset(int(episode_seed))


class CReflex:
    """The same crate through its C ABI (ctypes): how a non-Python host or a separate loader calls it in-process."""

    def __init__(self, so_path: str | Path, kind: str, config: dict):
        lib = ctypes.CDLL(str(so_path))
        lib.jl_dyn_abi_version.restype = ctypes.c_uint32
        lib.jl_dyn_new.restype = ctypes.c_void_p
        lib.jl_dyn_new.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.jl_dyn_reset.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.jl_dyn_tick.restype = ctypes.c_int32
        lib.jl_dyn_tick.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
        lib.jl_dyn_free.argtypes = [ctypes.c_void_p]
        if lib.jl_dyn_abi_version() != JL_DYN_ABI:
            raise RuntimeError("C ABI version mismatch")
        cfg = json.dumps(config).encode()
        self._lib = lib
        self._h = lib.jl_dyn_new(kind.encode(), cfg, len(cfg))
        if not self._h:
            raise RuntimeError(f"jl_dyn_new({kind}) failed")
        self.name = f"c:{kind}"
        self._ptrs = None

    def reset(self, episode_seed: int) -> None:
        self._lib.jl_dyn_reset(self._h, int(episode_seed))

    def tick(self, obs: np.ndarray, cmd: np.ndarray) -> int:
        if self._ptrs is None or self._ptrs[0] != obs.ctypes.data or self._ptrs[1] != cmd.ctypes.data:
            self._ptrs = (obs.ctypes.data, cmd.ctypes.data)
        return self._lib.jl_dyn_tick(self._h, self._ptrs[0], OBS_LEN, self._ptrs[1], CMD_LEN)

    def __del__(self):
        if getattr(self, "_h", None):
            self._lib.jl_dyn_free(self._h)
            self._h = None
