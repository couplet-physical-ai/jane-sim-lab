//! One shared object, two entry points into the same reflexes:
//! - Python (pyo3 abi3, as Jane's library `jl-py` is built): `jldyn_rs.Reflex(kind, config_json)` with
//!   `reset(attempt)`, `tick(obs, cmd) -> int` on host-owned numpy f64 buffers (zero copy), `name()`;
//!   `jldyn_rs.abi_version()`.
//! - C (in-process, any host): `jl_dyn_abi_version`, `jl_dyn_new`, `jl_dyn_reset`, `jl_dyn_tick`, `jl_dyn_free`.
//! The only `unsafe` is here, in the lab-owned loader (as in jl-py / jl-gpu), never in a reflex.

use jl_dyn_abi::{Cmd, Obs, Status, CMD_LEN, JL_DYN_ABI, OBS_LEN};
use numpy::{PyReadonlyArray1, PyReadwriteArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

type Inner = Box<dyn jl_dyn_abi::Reflex>;

fn tick_into(inner: &mut Inner, cmd: &mut Cmd, obs: &[f64], out: &mut [f64]) -> i32 {
    let Ok(o) = Obs::new(obs) else { return -2 };
    let Ok(out) = <&mut [f64; CMD_LEN]>::try_from(out) else { return -3 };
    let st = inner.tick(&o, cmd);
    if st == Status::New {
        cmd.write(out);
    }
    st.code()
}

#[pyclass(unsendable, name = "Reflex")]
struct PyReflex {
    inner: Inner,
    cmd: Cmd,
}

#[pymethods]
impl PyReflex {
    #[new]
    fn new(kind: &str, config: &str) -> PyResult<Self> {
        let inner = jl_dyn_examples::make(kind, config).map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
        Ok(Self { inner, cmd: Cmd::default() })
    }

    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn reset(&mut self, attempt: u64) {
        self.inner.reset(attempt);
    }

    fn tick(&mut self, obs: PyReadonlyArray1<'_, f64>, mut cmd: PyReadwriteArray1<'_, f64>) -> PyResult<i32> {
        let o = obs.as_slice().map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let c = cmd.as_slice_mut().map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(tick_into(&mut self.inner, &mut self.cmd, o, c))
    }
}

#[pyfunction]
const fn abi_version() -> u32 {
    JL_DYN_ABI
}

#[pymodule]
fn jldyn_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyReflex>()?;
    m.add_function(wrap_pyfunction!(abi_version, m)?)?;
    Ok(())
}

// ---------------------------------------------------------------- C ABI

pub struct Handle {
    inner: Inner,
    cmd: Cmd,
}

#[no_mangle]
pub extern "C" fn jl_dyn_abi_version() -> u32 {
    JL_DYN_ABI
}

/// # Safety
/// `kind` is a NUL-terminated string; `cfg` points to `len` bytes of UTF-8 JSON. Returns null on failure.
#[no_mangle]
pub unsafe extern "C" fn jl_dyn_new(kind: *const std::ffi::c_char, cfg: *const u8, len: usize) -> *mut Handle {
    if kind.is_null() || cfg.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(kind) = unsafe { std::ffi::CStr::from_ptr(kind) }.to_str() else { return std::ptr::null_mut() };
    let Ok(cfg) = std::str::from_utf8(unsafe { std::slice::from_raw_parts(cfg, len) }) else {
        return std::ptr::null_mut();
    };
    match jl_dyn_examples::make(kind, cfg) {
        Ok(inner) => Box::into_raw(Box::new(Handle { inner, cmd: Cmd::default() })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `h` came from `jl_dyn_new` and was not freed.
#[no_mangle]
pub unsafe extern "C" fn jl_dyn_reset(h: *mut Handle, attempt: u64) {
    if let Some(h) = unsafe { h.as_mut() } {
        h.inner.reset(attempt);
    }
}

/// # Safety
/// `h` from `jl_dyn_new`; `obs` points to `n_obs` f64, `cmd` to `n_cmd` f64, not overlapping.
#[no_mangle]
pub unsafe extern "C" fn jl_dyn_tick(h: *mut Handle, obs: *const f64, n_obs: usize, cmd: *mut f64, n_cmd: usize) -> i32 {
    let Some(h) = (unsafe { h.as_mut() }) else { return -4 };
    if obs.is_null() || cmd.is_null() || n_obs != OBS_LEN || n_cmd != CMD_LEN {
        return -3;
    }
    let o = unsafe { std::slice::from_raw_parts(obs, n_obs) };
    let c = unsafe { std::slice::from_raw_parts_mut(cmd, n_cmd) };
    tick_into(&mut h.inner, &mut h.cmd, o, c)
}

/// # Safety
/// `h` from `jl_dyn_new`, freed once.
#[no_mangle]
pub unsafe extern "C" fn jl_dyn_free(h: *mut Handle) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h) });
    }
}
