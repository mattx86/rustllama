//! Fatal-signal report (Linux): on SIGSEGV / SIGBUS / SIGILL / SIGFPE, one block on stderr
//! — the signal, its fault address, the thread's name and id, the faulting pc / sp, the
//! executable's load base, and every word of the thread's stack (from sp, 128 KiB) that
//! points into the executable's code, as `exe+0x…` offsets for
//! `addr2line -f -C -e <binary> <offset>` — then the previous handler (Rust's stack-overflow
//! check), or the default action, runs as before.
//!
//! Why: a server died on a call through a corrupted pointer with nothing in its log but the
//! kernel's one line (`segfault at … ip … sp …`): no core (apport), no panic, the faulting
//! pc garbage, so nothing to say where it came from. The return addresses left on the
//! stack name the caller. Release builds keep no frame pointers, so a stack scan, not a
//! frame walk: a word that only looks like a return address can show up too.
//!
//! Async-signal-safe as far as it goes: no allocation (a fixed buffer formatted by
//! `core::fmt`, written with `write(2)`), the stack read through `process_vm_readv` on
//! this process — a short read past the stack's end instead of a second fault.
//! `RUSTLLAMA_SIGNAL_REPORT=0` leaves the handlers alone.

use std::ffi::{c_int, c_void};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::OnceLock;

const SIGNALS: [c_int; 4] = [libc::SIGSEGV, libc::SIGBUS, libc::SIGILL, libc::SIGFPE];

/// The executable's load base (its mapping at file offset 0) and its code range, from
/// `/proc/self/maps` at install.
static EXE_BASE: AtomicUsize = AtomicUsize::new(0);
static TEXT_LO: AtomicUsize = AtomicUsize::new(0);
static TEXT_HI: AtomicUsize = AtomicUsize::new(0);
/// The handlers installed before ours (Rust's own SIGSEGV / SIGBUS stack-overflow check).
static PREV: OnceLock<Vec<(c_int, libc::sigaction)>> = OnceLock::new();
/// One report a process: a second thread faulting meanwhile goes straight on.
static BUSY: AtomicBool = AtomicBool::new(false);

/// Stack words scanned from sp, and return-address candidates printed at most.
const SCAN_WORDS: usize = 16384;
const MAX_HITS: usize = 64;

pub(super) fn install() {
    if std::env::var("RUSTLLAMA_SIGNAL_REPORT").is_ok_and(|v| v.trim() == "0") {
        return;
    }
    exe_ranges();
    let mut prev = Vec::new();
    for &sig in &SIGNALS {
        // SAFETY: a query of the current action into a zeroed struct.
        unsafe {
            let mut old: libc::sigaction = std::mem::zeroed();
            if libc::sigaction(sig, std::ptr::null(), &mut old) == 0 {
                prev.push((sig, old));
            }
        }
    }
    if PREV.set(prev).is_err() {
        return;
    }
    for &sig in &SIGNALS {
        // SAFETY: a plain SA_SIGINFO handler; the alternate stack where the thread has one
        // (Rust's threads do), so a stack overflow still reaches the handler.
        unsafe {
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction =
                handler as extern "C" fn(c_int, *mut libc::siginfo_t, *mut c_void) as usize;
            sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
            libc::sigemptyset(&mut sa.sa_mask);
            libc::sigaction(sig, &sa, std::ptr::null_mut());
        }
    }
}

/// The executable's load base and code range, from `/proc/self/maps`.
fn exe_ranges() {
    let Ok(exe) = std::fs::read_link("/proc/self/exe") else {
        return;
    };
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
        return;
    };
    let exe = exe.to_string_lossy();
    let (mut base, mut lo, mut hi) = (usize::MAX, usize::MAX, 0usize);
    for line in maps.lines() {
        // start-end perms offset dev inode path
        let mut f = line.splitn(6, ' ');
        let (Some(range), Some(perms), Some(off), _, _, Some(path)) =
            (f.next(), f.next(), f.next(), f.next(), f.next(), f.next())
        else {
            continue;
        };
        if path.trim_start() != exe {
            continue;
        }
        let Some((a, b)) = range.split_once('-') else {
            continue;
        };
        let (Ok(a), Ok(b), Ok(off)) = (
            usize::from_str_radix(a, 16),
            usize::from_str_radix(b, 16),
            usize::from_str_radix(off, 16),
        ) else {
            continue;
        };
        if off == 0 {
            base = base.min(a);
        }
        if perms.contains('x') {
            lo = lo.min(a);
            hi = hi.max(b);
        }
    }
    if base != usize::MAX && lo < hi {
        EXE_BASE.store(base, Ordering::Relaxed);
        TEXT_LO.store(lo, Ordering::Relaxed);
        TEXT_HI.store(hi, Ordering::Relaxed);
    }
}

extern "C" fn handler(sig: c_int, info: *mut libc::siginfo_t, ctx: *mut c_void) {
    if !BUSY.swap(true, Ordering::SeqCst) {
        // SAFETY: the kernel's siginfo / ucontext for this signal.
        unsafe { report(sig, info, ctx) };
    }
    // SAFETY: as above.
    unsafe { chain(sig, info, ctx) };
}

/// Hand the signal on: to the handler installed before ours, else back to the default
/// action — returning re-runs the faulting instruction, which then takes it (a signal
/// sent by `kill` is raised again instead).
unsafe fn chain(sig: c_int, info: *mut libc::siginfo_t, ctx: *mut c_void) {
    let prev = PREV
        .get()
        .and_then(|v| v.iter().find(|(s, _)| *s == sig).map(|(_, a)| *a));
    let sent = info.is_null() || (*info).si_code <= 0;
    match prev {
        Some(a) if a.sa_sigaction != libc::SIG_DFL && a.sa_sigaction != libc::SIG_IGN => {
            if a.sa_flags & libc::SA_SIGINFO != 0 {
                let f = std::mem::transmute::<
                    usize,
                    extern "C" fn(c_int, *mut libc::siginfo_t, *mut c_void),
                >(a.sa_sigaction);
                f(sig, info, ctx);
            } else {
                let f = std::mem::transmute::<usize, extern "C" fn(c_int)>(a.sa_sigaction);
                f(sig);
            }
        }
        _ => {
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = libc::SIG_DFL;
            libc::sigemptyset(&mut sa.sa_mask);
            libc::sigaction(sig, &sa, std::ptr::null_mut());
        }
    }
    if sent {
        libc::raise(sig);
    }
}

/// A fixed buffer `core::fmt` writes into (truncated when full), flushed to stderr.
struct Out {
    buf: [u8; 512],
    len: usize,
}

impl Out {
    fn flush(&mut self) {
        let mut at = 0;
        while at < self.len {
            // SAFETY: the buffer's initialized bytes.
            let r = unsafe { libc::write(2, self.buf[at..].as_ptr().cast(), self.len - at) };
            if r <= 0 {
                break;
            }
            at += r as usize;
        }
        self.len = 0;
    }
}

impl std::fmt::Write for Out {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let n = s.len().min(self.buf.len() - self.len);
        self.buf[self.len..self.len + n].copy_from_slice(&s.as_bytes()[..n]);
        self.len += n;
        Ok(())
    }
}

/// `addr` as an offset into the executable's code, where it is one.
struct Exe(usize);

impl std::fmt::Display for Exe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (lo, hi) = (
            TEXT_LO.load(Ordering::Relaxed),
            TEXT_HI.load(Ordering::Relaxed),
        );
        if (lo..hi).contains(&self.0) {
            write!(f, " (exe+{:#x})", self.0 - EXE_BASE.load(Ordering::Relaxed))
        } else {
            Ok(())
        }
    }
}

/// The faulting pc, sp and (aarch64) link register.
#[cfg(target_arch = "x86_64")]
unsafe fn regs(ctx: *mut c_void) -> (usize, usize, usize) {
    if ctx.is_null() {
        return (0, 0, 0);
    }
    let g = &(*(ctx as *const libc::ucontext_t)).uc_mcontext.gregs;
    (
        g[libc::REG_RIP as usize] as usize,
        g[libc::REG_RSP as usize] as usize,
        0,
    )
}

#[cfg(target_arch = "aarch64")]
unsafe fn regs(ctx: *mut c_void) -> (usize, usize, usize) {
    if ctx.is_null() {
        return (0, 0, 0);
    }
    let m = &(*(ctx as *const libc::ucontext_t)).uc_mcontext;
    (m.pc as usize, m.sp as usize, m.regs[30] as usize)
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
unsafe fn regs(_ctx: *mut c_void) -> (usize, usize, usize) {
    (0, 0, 0)
}

unsafe fn report(sig: c_int, info: *mut libc::siginfo_t, ctx: *mut c_void) {
    let mut o = Out {
        buf: [0; 512],
        len: 0,
    };
    let name = match sig {
        libc::SIGSEGV => "SIGSEGV",
        libc::SIGBUS => "SIGBUS",
        libc::SIGILL => "SIGILL",
        libc::SIGFPE => "SIGFPE",
        _ => "signal",
    };
    let (addr, code) = if info.is_null() {
        (0, 0)
    } else {
        ((*info).si_addr() as usize, (*info).si_code)
    };
    let mut tn = [0u8; 17];
    libc::prctl(libc::PR_GET_NAME, tn.as_mut_ptr() as libc::c_ulong, 0, 0, 0);
    let tl = tn.iter().position(|&b| b == 0).unwrap_or(16);
    let tname = std::str::from_utf8(&tn[..tl]).unwrap_or("?");
    let tid = libc::syscall(libc::SYS_gettid);
    let _ = write!(
        o,
        "\nrustllama: fatal {name} (si_code {code}) at address {addr:#x}, thread \"{tname}\" \
         tid {tid}\n"
    );
    o.flush();
    let (pc, sp, lr) = regs(ctx);
    let _ = write!(o, "  pc {pc:#x}{}  sp {sp:#x}", Exe(pc));
    if lr != 0 {
        let _ = write!(o, "  lr {lr:#x}{}", Exe(lr));
    }
    let _ = writeln!(o, "  exe base {:#x}", EXE_BASE.load(Ordering::Relaxed));
    o.flush();
    if sp == 0 || TEXT_HI.load(Ordering::Relaxed) == 0 {
        return;
    }
    let _ = writeln!(
        o,
        "  code addresses on the stack (addr2line -f -C -e <binary> <offset>):"
    );
    o.flush();
    let (lo, hi) = (
        TEXT_LO.load(Ordering::Relaxed),
        TEXT_HI.load(Ordering::Relaxed),
    );
    let base = EXE_BASE.load(Ordering::Relaxed);
    let pid = libc::getpid();
    let mut words = [0usize; 64];
    let (mut at, mut hits) = (0usize, 0usize);
    while at < SCAN_WORDS && hits < MAX_HITS {
        let local = libc::iovec {
            iov_base: words.as_mut_ptr().cast(),
            iov_len: std::mem::size_of_val(&words),
        };
        let remote = libc::iovec {
            iov_base: (sp + at * 8) as *mut c_void,
            iov_len: std::mem::size_of_val(&words),
        };
        let r = libc::process_vm_readv(pid, &local, 1, &remote, 1, 0);
        if r <= 0 {
            break;
        }
        let got = r as usize / 8;
        for (i, &w) in words[..got].iter().enumerate() {
            if (lo..hi).contains(&w) && hits < MAX_HITS {
                let _ = writeln!(o, "    [sp+{:#x}] exe+{:#x}", (at + i) * 8, w - base);
                o.flush();
                hits += 1;
            }
        }
        if got < words.len() {
            break;
        }
        at += got;
    }
}
