//! A small persistent thread pool for the decode step's many short parallel calls.
//!
//! A one-token forward issues a few hundred parallel calls (q / k / v, o, gate / up, down
//! and attention, every layer) of tens of microseconds each. Through rayon each one is a
//! cold injection from a non-pool thread — the job pushed to the global injector, sleeping
//! workers woken, the caller blocked on a condvar until the last chunk ends — plus
//! rayon's binary splitting of the range. Profiled on a 10-core Broadwell decoding
//! Qwen3-0.6B, ~20% of the samples sat in that machinery (`wait_until_cold`, crossbeam
//! epoch pinning, `sched_yield`, futex).
//!
//! Here the workers spin on a state word between calls: a call publishes its job, opens a
//! new epoch, and runs tasks itself; a worker that sees the open epoch JOINS it (one CAS on
//! the word's count of active workers) and takes task indices from the same atomic counter
//! as the caller. When the counter runs dry the caller closes the epoch — no worker joins
//! after that — and waits only for the workers that did join to leave (so none can still
//! hold the job when its closure goes away). A worker that was descheduled, parked, or just
//! late never holds a call up: it skips the closed epoch (waiting for every worker to ack
//! each call halved decode on a 6P + 8E-core laptop, where some of the 19 workers were
//! always off-CPU). A worker idle for [`SPIN_TIME`] parks on a condvar, so an idle process
//! does not burn CPU — and so the pool does not crowd rayon (prefill) off the cores: past a
//! short pure-spin window the waiting loop also yields.
//!
//! One caller at a time: a second thread arriving while the pool is busy (another
//! request's decode), a call from inside a pool task or a rayon worker, or
//! `RUSTLLAMA_CPU_SPIN_POOL=0` takes rayon instead — the same tasks, so the same results.

use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// How long an idle worker spins (then yields) before parking.
const SPIN_TIME: Duration = Duration::from_micros(500);
/// Spin iterations before the waiting loop starts yielding to other threads.
const PURE_SPINS: u32 = 1 << 12;

#[repr(align(128))]
struct Padded<T>(T);

/// The job of the current epoch: a type-erased `&(dyn Fn(usize) + Sync)` and its task
/// count. Written by the caller before the epoch bump that publishes it; read by workers
/// after they observe that bump; never touched again until every worker has acked.
struct Job {
    f: *const (dyn Fn(usize) + Sync),
    n: usize,
}

/// `Shared::st`: the epoch in the high bits, then whether it is closed, then the workers
/// inside it.
const ACTIVE: u64 = 0xFFFF;
const CLOSED: u64 = 1 << 16;
const EPOCH_SHIFT: u32 = 17;

struct Shared {
    st: Padded<AtomicU64>,
    next: Padded<AtomicUsize>,
    job: UnsafeCell<Job>,
    busy: AtomicBool,
    panicked: AtomicBool,
    sleepers: AtomicUsize,
    lock: Mutex<()>,
    cv: Condvar,
    workers: usize,
}

// SAFETY: `job` is written only by the caller holding `busy` while no worker is inside an
// epoch, and read only by workers inside one (joined, not yet left; see above).
unsafe impl Sync for Shared {}

thread_local! {
    /// Set on pool workers and on a caller while it runs its call's tasks: a nested call
    /// takes rayon (the pool is single-job).
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

fn shared() -> Option<&'static Shared> {
    static POOL: OnceLock<Option<&'static Shared>> = OnceLock::new();
    *POOL.get_or_init(|| {
        if std::env::var("RUSTLLAMA_CPU_SPIN_POOL").is_ok_and(|v| v == "0") {
            return None;
        }
        // the caller is one of the threads: the rest are workers
        let workers = pool_size().saturating_sub(1);
        if workers == 0 {
            return None;
        }
        let sh: &'static Shared = Box::leak(Box::new(Shared {
            // epoch 0, closed: nothing to join until the first call
            st: Padded(AtomicU64::new(CLOSED)),
            next: Padded(AtomicUsize::new(0)),
            job: UnsafeCell::new(Job { f: &NOOP, n: 0 }),
            busy: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            sleepers: AtomicUsize::new(0),
            lock: Mutex::new(()),
            cv: Condvar::new(),
            workers,
        }));
        for i in 0..workers {
            let spawned = std::thread::Builder::new()
                .name(format!("rl-spin-{i}"))
                .spawn(move || worker(sh));
            if spawned.is_err() {
                // the ones that did start just never get a job
                return None;
            }
        }
        Some(sh)
    })
}

/// Threads a call spreads over, the caller included: `RUSTLLAMA_CPU_SPIN_THREADS`, else the
/// rayon pool's size (which `install_thread_pool` sets from `[inference].threads`) — on a
/// hybrid CPU at most its performance cores. A one-token matvec is memory-bound and a call
/// ends with its slowest task: on a 6P + 8E-core laptop, six threads decoded Qwen3-0.6B at
/// 33.4 tok/s and all twenty at 29.4. (Prefill's GEMMs, on rayon, still take every core.)
/// Not on Apple Silicon: its efficiency cores sit on the same memory fabric at a much
/// smaller speed gap, and the tasks are taken dynamically (four a thread), so they add
/// bandwidth rather than a straggler — an M4 (4P + 6E), 4 / 8 / 10 threads: Qwen3-0.6B Q8_0
/// 79.7 / 90.8 / 102.8 tok/s, Qwen3-4B Q4_K_M 28.1 / 40.8 / 38.7.
fn pool_size() -> usize {
    if let Some(n) = std::env::var("RUSTLLAMA_CPU_SPIN_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
    {
        return n;
    }
    let r = rayon::current_num_threads();
    if cfg!(target_os = "macos") {
        return r;
    }
    match crate::hostinfo::detect().performance {
        Some(p) if p >= 2 => r.min(p),
        _ => r,
    }
}

fn noop(_: usize) {}
static NOOP: fn(usize) = noop;

fn worker(sh: &'static Shared) {
    INSIDE.with(|c| c.set(true));
    let mut seen = 0u64;
    loop {
        seen = join_next_epoch(sh, seen);
        // SAFETY: the epoch this thread joined (its CAS, Acquire) published the job, which
        // stays valid until this thread leaves below.
        let job = unsafe { &*sh.job.get() };
        let f = unsafe { &*job.f };
        let n = job.n;
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
            let i = sh.next.0.fetch_add(1, Relaxed);
            if i >= n {
                break;
            }
            f(i);
        }));
        if run.is_err() {
            // keep the caller from waiting forever; it re-raises
            sh.next.0.store(usize::MAX / 2, Relaxed);
            sh.panicked.store(true, Relaxed);
        }
        // leave (Release: the tasks' writes before the caller's return)
        sh.st.0.fetch_sub(1, Release);
    }
}

/// Wait for an open epoch past `seen` and join it; returns its number. An epoch that
/// closes before this thread gets in is skipped.
fn join_next_epoch(sh: &Shared, mut seen: u64) -> u64 {
    let mut spins = 0u32;
    let mut since: Option<Instant> = None;
    loop {
        let s = sh.st.0.load(Acquire);
        let e = s >> EPOCH_SHIFT;
        if e != seen {
            if s & CLOSED != 0 {
                seen = e;
                continue;
            }
            if sh
                .st
                .0
                .compare_exchange_weak(s, s + 1, Acquire, Relaxed)
                .is_ok()
            {
                return e;
            }
            continue;
        }
        spins = spins.wrapping_add(1);
        if spins < PURE_SPINS {
            std::hint::spin_loop();
            continue;
        }
        std::thread::yield_now();
        let t = *since.get_or_insert_with(Instant::now);
        if t.elapsed() < SPIN_TIME {
            continue;
        }
        // park: count ourselves a sleeper and re-check under the lock, so a bump that
        // raced the count is seen here or its caller sees the count and notifies
        let mut g = sh.lock.lock().unwrap_or_else(|p| p.into_inner());
        sh.sleepers.fetch_add(1, SeqCst);
        while sh.st.0.load(SeqCst) >> EPOCH_SHIFT == seen {
            g = sh.cv.wait(g).unwrap_or_else(|p| p.into_inner());
        }
        sh.sleepers.fetch_sub(1, SeqCst);
        drop(g);
        spins = 0;
        since = None;
    }
}

/// Run `f(i)` for every `i` in `0..n` across the pool's workers and the calling thread,
/// returning when all have run. Tasks run in no particular order or thread; `f` must
/// write disjoint data per task. Falls back to rayon (the same tasks) when the pool is
/// off, busy with another caller, or called from inside a task.
pub fn par_for(n: usize, f: impl Fn(usize) + Sync) {
    if n == 0 {
        return;
    }
    if n == 1 {
        f(0);
        return;
    }
    // a rayon worker is already inside a parallel region (MoE experts, a prefill chunk):
    // the pool's threads on top of rayon's would oversubscribe the cores
    let nested = INSIDE.with(|c| c.get()) || rayon::current_thread_index().is_some();
    let pool = shared().filter(|_| !nested);
    let Some(sh) = pool.filter(|sh| {
        sh.busy
            .compare_exchange(false, true, Acquire, Relaxed)
            .is_ok()
    }) else {
        use rayon::prelude::*;
        (0..n).into_par_iter().for_each(&f);
        return;
    };
    let fr: &(dyn Fn(usize) + Sync) = &f;
    // SAFETY: erase the closure's lifetime: this call does not return before every worker
    // that joined this epoch has left it, and none joins after it closes.
    let fp: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(fr) };
    // SAFETY: `busy` is ours and the previous epoch is closed with nobody inside (see the
    // wait below), so no thread reads the job concurrently.
    unsafe {
        *sh.job.get() = Job { f: fp, n };
    }
    sh.next.0.store(0, Relaxed);
    // open the next epoch (Release: the job before any join)
    let e = (sh.st.0.load(Relaxed) >> EPOCH_SHIFT) + 1;
    sh.st.0.store(e << EPOCH_SHIFT, SeqCst);
    if sh.sleepers.load(SeqCst) > 0 {
        let _g = sh.lock.lock().unwrap_or_else(|p| p.into_inner());
        sh.cv.notify_all();
    }
    INSIDE.with(|c| c.set(true));
    let mine = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
        let i = sh.next.0.fetch_add(1, Relaxed);
        if i >= n {
            break;
        }
        f(i);
    }));
    if mine.is_err() {
        sh.next.0.store(usize::MAX / 2, Relaxed);
    }
    INSIDE.with(|c| c.set(false));
    // close it — no one joins from here — and wait for those inside to leave (Acquire:
    // their tasks' writes)
    sh.st.0.fetch_or(CLOSED, AcqRel);
    let mut spins = 0u32;
    while sh.st.0.load(Acquire) & ACTIVE != 0 {
        spins = spins.wrapping_add(1);
        if spins < PURE_SPINS {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
    let worker_panic = sh.panicked.swap(false, Relaxed);
    sh.busy.store(false, Release);
    if let Err(p) = mine {
        std::panic::resume_unwind(p);
    }
    if worker_panic {
        panic!("spin_pool: a task panicked on a worker thread");
    }
}

/// Whether a [`par_for`] from this thread would run on the pool now: it exists, this is
/// not a pool task or a rayon worker, and no other caller holds it. (A call that would fall
/// back injects into rayon from outside its pool — ~50 us — which a few microseconds of
/// work does not repay; such callers run serially instead.) Racy by nature: another caller
/// may take the pool first, and the call then still runs, on rayon.
pub fn free_here() -> bool {
    !INSIDE.with(|c| c.get())
        && rayon::current_thread_index().is_none()
        && shared().is_some_and(|sh| !sh.busy.load(Relaxed))
}

/// Threads a [`par_for`] call spreads over (workers + the caller).
pub fn threads() -> usize {
    shared().map_or_else(rayon::current_num_threads, |sh| sh.workers + 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    #[test]
    fn runs_every_task_once() {
        for n in [1usize, 2, 7, 64, 1000] {
            let hits: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
            for _ in 0..50 {
                par_for(n, |i| {
                    hits[i].fetch_add(1, Relaxed);
                });
            }
            assert!(hits.iter().all(|h| h.load(Relaxed) == 50), "n = {n}");
        }
    }

    #[test]
    fn concurrent_callers_and_nesting_fall_back() {
        let total = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..100 {
                        par_for(16, |_| {
                            par_for(4, |_| {
                                total.fetch_add(1, Relaxed);
                            });
                        });
                    }
                });
            }
        });
        assert_eq!(total.load(Relaxed), 4 * 100 * 16 * 4);
    }

    #[test]
    fn survives_idle_park() {
        let c = AtomicUsize::new(0);
        par_for(32, |_| {
            c.fetch_add(1, Relaxed);
        });
        std::thread::sleep(SPIN_TIME * 4);
        par_for(32, |_| {
            c.fetch_add(1, Relaxed);
        });
        assert_eq!(c.load(Relaxed), 64);
    }
}
