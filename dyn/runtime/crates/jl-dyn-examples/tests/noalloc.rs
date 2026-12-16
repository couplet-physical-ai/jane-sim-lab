//! The ABI's "no allocation in tick" rule, measured: a counting global allocator around 10 000 ticks of `aim`
//! fed a synthetic tracker stream (after a warm-up tick).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use jl_dyn_abi::{Cmd, Obs, Status, OBS_LEN, O_ABI, O_NSAMP, O_SAMPLES, O_T};

struct Counting;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::SeqCst);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static A: Counting = Counting;

fn obs_at(k: u32) -> [f64; OBS_LEN] {
    let mut b = [0.0; OBS_LEN];
    b[O_ABI] = 1.0;
    let t = f64::from(k) / 480.0;
    b[O_T] = t;
    b[O_NSAMP] = 1.0;
    let tc = t - 0.02;
    b[O_SAMPLES..O_SAMPLES + 6].copy_from_slice(&[tc, t, 2.0 - 4.0 * tc, 0.1, 1.0 + 2.0 * tc - 4.9 * tc * tc, 0.002]);
    b
}

#[test]
fn tick_does_not_allocate_and_state_survives() {
    let mut r = jl_dyn_examples::make("aim", r#"{"q_hold": [0, 0.9, 1.0, -0.3, 0, 0]}"#).expect("aim");
    let mut cmd = Cmd::default();
    let b0 = obs_at(0);
    assert_eq!(r.tick(&Obs::new(&b0).expect("obs"), &mut cmd), Status::New);
    let bufs: Vec<[f64; OBS_LEN]> = (1..10_000).map(obs_at).collect();
    let before = ALLOCS.load(Ordering::SeqCst);
    let mut last_q0 = 0.0;
    for b in &bufs {
        let o = Obs::new(b).expect("obs");
        assert_eq!(r.tick(&o, &mut cmd), Status::New);
        last_q0 = cmd.q[0];
    }
    let after = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(after - before, 0, "tick allocated");
    // the base joint turned toward the (moving) ball: needs the fit, which needs >= 8 samples kept across ticks
    assert!(last_q0.abs() > 1e-6);
}
