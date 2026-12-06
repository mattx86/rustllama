//! What the CPU kernels are running on: the CPU's name, its physical / logical core counts
//! (and the performance-core count on a hybrid part), and the SIMD features the kernels
//! dispatch on — printed by `model bench` and `doctor --kernel-bench` so a number is never
//! separated from the ISA it was measured with (an AVX2 Broadwell, an AVX-VNNI Raptor Lake
//! with P- and E-cores, a DGX Spark's Cortex-X925 + A725 with dotprod / i8mm / SVE2).

/// The host CPU as the kernels see it.
#[derive(Clone, Debug, Default)]
pub struct HostCpu {
    /// Brand string (x86 CPUID, macOS sysctl) or the Arm core names (Linux `/proc/cpuinfo`).
    pub name: String,
    /// Logical processors (what rayon's default pool uses).
    pub logical: usize,
    /// Physical cores, where the OS reports them.
    pub physical: Option<usize>,
    /// Cores of the fastest class on a hybrid CPU (P-cores, Arm "big" cores); `None` when
    /// every core is the same class or the OS does not say.
    pub performance: Option<usize>,
    /// SIMD / matrix features the CPU kernels can use, in the CPU's own vocabulary.
    pub features: Vec<&'static str>,
}

impl HostCpu {
    /// One line: `name · 10 cores / 20 threads · AVX2 FMA F16C`.
    pub fn summary(&self) -> String {
        let cores = match (self.physical, self.performance) {
            (Some(p), Some(perf)) => {
                format!("{p} cores ({perf} performance) / {} threads", self.logical)
            }
            (Some(p), None) => format!("{p} cores / {} threads", self.logical),
            _ => format!("{} threads", self.logical),
        };
        format!("{} · {cores} · {}", self.name, self.features.join(" "))
    }
}

/// Worker threads in the CPU kernels' (rayon) pool.
pub fn pool_threads() -> usize {
    rayon::current_num_threads()
}

/// Probe the host (cheap; no caching needed).
pub fn detect() -> HostCpu {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let (physical, performance) = os_cores();
    HostCpu {
        name: cpu_name(),
        logical,
        physical,
        performance,
        features: features(),
    }
}

/// The CPU kernels' instruction-set level, short: what the W8A8 / attention / matvec
/// dispatch picks on this host.
// CPUID is a safe fn on newer toolchains, unsafe at the MSRV
#[allow(unused_unsafe)]
pub fn features() -> Vec<&'static str> {
    #[allow(unused_mut)]
    let mut f: Vec<&'static str> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::__cpuid_count;
        if is_x86_feature_detected!("avx2") {
            f.push("AVX2");
        } else if is_x86_feature_detected!("avx") {
            f.push("AVX");
        }
        if is_x86_feature_detected!("fma") {
            f.push("FMA");
        }
        if is_x86_feature_detected!("f16c") {
            f.push("F16C");
        }
        // SAFETY: CPUID is present on every x86_64 CPU.
        let max = unsafe { __cpuid_count(0, 0) }.eax;
        // the AVX-512 bits only count where the OS saves the state (avx512f detected)
        let avx512 = is_x86_feature_detected!("avx512f");
        if max >= 7 {
            // SAFETY: as above; leaf 7 exists (max >= 7).
            let (l7, l71) = unsafe { (__cpuid_count(7, 0), __cpuid_count(7, 1)) };
            if avx512 {
                f.push("AVX-512F");
                if l7.ebx & (1 << 30) != 0 {
                    f.push("AVX-512BW");
                }
                if l7.ecx & (1 << 11) != 0 {
                    f.push("AVX-512-VNNI");
                }
                if l71.eax & (1 << 5) != 0 {
                    f.push("AVX-512-BF16");
                }
                if l7.edx & (1 << 23) != 0 {
                    f.push("AVX-512-FP16");
                }
            }
            if is_x86_feature_detected!("avx2") && l71.eax & (1 << 4) != 0 {
                f.push("AVX-VNNI");
            }
            if l7.edx & (1 << 25) != 0 {
                f.push("AMX-INT8");
            }
            if l7.edx & (1 << 22) != 0 {
                f.push("AMX-BF16");
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::is_aarch64_feature_detected as has;
        f.push("NEON");
        if has!("fp16") {
            f.push("FP16");
        }
        if has!("dotprod") {
            f.push("DOTPROD");
        }
        if has!("i8mm") {
            f.push("I8MM");
        }
        if has!("bf16") {
            f.push("BF16");
        }
        if has!("sve") {
            f.push("SVE");
        }
        if has!("sve2") {
            f.push("SVE2");
        }
    }
    f
}

#[allow(unused_unsafe)]
fn cpu_name() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::__cpuid;
        // SAFETY: CPUID is present on every x86_64 CPU; the brand leaves are checked first.
        let ext = unsafe { __cpuid(0x8000_0000) }.eax;
        if ext >= 0x8000_0004 {
            let mut b = Vec::with_capacity(48);
            for leaf in 0x8000_0002u32..=0x8000_0004 {
                // SAFETY: as above.
                let r = unsafe { __cpuid(leaf) };
                for w in [r.eax, r.ebx, r.ecx, r.edx] {
                    b.extend_from_slice(&w.to_le_bytes());
                }
            }
            let s = String::from_utf8_lossy(&b);
            let s = s.trim_matches(char::from(0)).trim();
            if !s.is_empty() {
                return s.split_whitespace().collect::<Vec<_>>().join(" ");
            }
        }
    }
    #[cfg(target_os = "macos")]
    if let Some(s) = macos::sysctl_string("machdep.cpu.brand_string") {
        return s;
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    if let Some(s) = linux_arm_core_names() {
        return s;
    }
    std::env::consts::ARCH.to_string()
}

/// Distinct Arm core types from `/proc/cpuinfo` ("CPU implementer" / "CPU part"), with
/// a count each: `10× Cortex-X925 + 10× Cortex-A725`.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn linux_arm_core_names() -> Option<String> {
    let info = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let mut parts: Vec<(u32, u32, usize)> = Vec::new();
    let mut imp = 0u32;
    for line in info.lines() {
        let mut kv = line.splitn(2, ':');
        let (k, v) = (kv.next()?.trim(), kv.next().unwrap_or("").trim());
        let hex = || u32::from_str_radix(v.trim_start_matches("0x"), 16).ok();
        match k {
            "CPU implementer" => imp = hex().unwrap_or(0),
            "CPU part" => {
                let p = hex().unwrap_or(0);
                match parts.iter_mut().find(|e| e.0 == imp && e.1 == p) {
                    Some(e) => e.2 += 1,
                    None => parts.push((imp, p, 1)),
                }
            }
            _ => {}
        }
    }
    if parts.is_empty() {
        return None;
    }
    let name = |imp: u32, p: u32| -> String {
        let known = match (imp, p) {
            (0x41, 0xd85) => Some("Cortex-X925"),
            (0x41, 0xd87) => Some("Cortex-A725"),
            (0x41, 0xd4f) => Some("Neoverse-V2"),
            (0x41, 0xd40) => Some("Neoverse-V1"),
            (0x41, 0xd49) => Some("Neoverse-N2"),
            (0x41, 0xd0c) => Some("Neoverse-N1"),
            _ => None,
        };
        known.map_or_else(|| format!("core {imp:#x}:{p:#x}"), str::to_string)
    };
    Some(
        parts
            .iter()
            .map(|&(i, p, n)| format!("{n}× {}", name(i, p)))
            .collect::<Vec<_>>()
            .join(" + "),
    )
}

/// (physical cores, performance-class cores on a hybrid part).
fn os_cores() -> (Option<usize>, Option<usize>) {
    #[cfg(target_os = "linux")]
    {
        // each core has exactly one distinct thread-siblings list (SMT siblings share it)
        let mut lists = std::collections::HashSet::new();
        let mut capacity: Vec<(String, u32)> = Vec::new();
        // Arm: each core's type from its MIDR (implementer, part number)
        let mut midr: Vec<(String, Option<u32>)> = Vec::new();
        if let Ok(rd) = std::fs::read_dir("/sys/devices/system/cpu") {
            for e in rd.flatten() {
                let n = e.file_name();
                let n = n.to_string_lossy();
                if !n.starts_with("cpu") || !n[3..].chars().all(|c| c.is_ascii_digit()) {
                    continue;
                }
                let p = e.path();
                let Ok(sib) = std::fs::read_to_string(p.join("topology/thread_siblings_list"))
                else {
                    continue;
                };
                let sib = sib.trim().to_string();
                // Arm big.LITTLE: a core's relative capacity (1024 = the biggest)
                if let Ok(c) = std::fs::read_to_string(p.join("cpu_capacity")) {
                    if let Ok(c) = c.trim().parse::<u32>() {
                        capacity.push((sib.clone(), c));
                    }
                }
                if let Ok(m) = std::fs::read_to_string(p.join("regs/identification/midr_el1")) {
                    let m = u64::from_str_radix(m.trim().trim_start_matches("0x"), 16).ok();
                    midr.push((sib.clone(), m.and_then(|m| arm_core_rank(m as u32))));
                }
                lists.insert(sib);
            }
        }
        let physical = (!lists.is_empty()).then_some(lists.len());
        // cores of the top class, if not every core is in it
        let top_class = |cls: &[(String, u32)]| {
            let top = cls.iter().map(|c| c.1).max()?;
            let big: std::collections::HashSet<&String> =
                cls.iter().filter(|c| c.1 == top).map(|c| &c.0).collect();
            (big.len() < lists.len()).then_some(big.len())
        };
        // The core type first: a DGX Spark's GB10 (10 Cortex-X925 + 10 Cortex-A725) may
        // report every core at the same capacity under ACPI, or the X925s at two capacities
        // (per-cluster clocks) — either way not "10 big cores". Only when every core's
        // type is known.
        let by_type: Option<Vec<(String, u32)>> = (!midr.is_empty() && midr.len() == lists.len())
            .then(|| {
                midr.iter()
                    .map(|(s, r)| r.map(|r| (s.clone(), r)))
                    .collect()
            })
            .flatten();
        let perf = by_type
            .as_deref()
            .and_then(top_class)
            .or_else(|| top_class(&capacity))
            .or_else(|| intel_hybrid_p_cores(lists.len()));
        (physical, perf)
    }
    #[cfg(windows)]
    {
        windows::cores()
    }
    #[cfg(target_os = "macos")]
    {
        let phys = macos::sysctl_u32("hw.physicalcpu").map(|v| v as usize);
        let p0 = macos::sysctl_u32("hw.perflevel0.physicalcpu").map(|v| v as usize);
        (phys, p0.filter(|&p| Some(p) != phys))
    }
    #[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
    {
        (None, None)
    }
}

/// An Arm core's performance class from its MIDR_EL1 (Arm Ltd. designs only; `None` for
/// any other part, so a host with an unknown core type is not classified): 3 = the X
/// series, 2 = the A7x "big" cores and the Neoverse server cores, 1 = the A5x "little" ones.
#[cfg(target_os = "linux")]
fn arm_core_rank(midr: u32) -> Option<u32> {
    let (imp, part) = (midr >> 24, (midr >> 4) & 0xfff);
    if imp != 0x41 {
        return None;
    }
    match part {
        // Cortex-X1, X1C, X2, X3, X4, X925
        0xd44 | 0xd4c | 0xd48 | 0xd4e | 0xd82 | 0xd85 => Some(3),
        // Cortex-A75, A76, A77, A78, A78C, A710, A715, A720, A725; Neoverse N1, V1, N2, V2
        0xd0a | 0xd0b | 0xd0d | 0xd41 | 0xd4b | 0xd47 | 0xd4d | 0xd81 | 0xd87 | 0xd0c | 0xd40
        | 0xd49 | 0xd4f => Some(2),
        // Cortex-A53, A55, A510, A520
        0xd03 | 0xd05 | 0xd46 | 0xd80 => Some(1),
        _ => None,
    }
}

/// P-cores of an Intel hybrid part on Linux: the `cpu_core` PMU lists the P-cores' logical
/// CPUs (`cpu_atom` the E-cores'); SMT siblings collapse to one core. `None` elsewhere.
#[cfg(target_os = "linux")]
fn intel_hybrid_p_cores(physical: usize) -> Option<usize> {
    let list = std::fs::read_to_string("/sys/devices/cpu_core/cpus").ok()?;
    let mut cores = std::collections::HashSet::new();
    for part in list.trim().split(',').filter(|p| !p.is_empty()) {
        let (a, b) = match part.split_once('-') {
            Some((a, b)) => (a.parse::<usize>().ok()?, b.parse::<usize>().ok()?),
            None => {
                let a = part.parse::<usize>().ok()?;
                (a, a)
            }
        };
        for cpu in a..=b {
            let sib = std::fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
            ))
            .ok()?;
            cores.insert(sib.trim().to_string());
        }
    }
    (!cores.is_empty() && cores.len() < physical).then_some(cores.len())
}

#[cfg(windows)]
mod windows {
    extern "system" {
        fn GetLogicalProcessorInformationEx(relation: u32, buf: *mut u8, len: *mut u32) -> i32;
    }

    /// `RelationProcessorCore` records: one per physical core, each with its
    /// `EfficiencyClass` (higher = faster; all equal on a non-hybrid part).
    pub(super) fn cores() -> (Option<usize>, Option<usize>) {
        const RELATION_PROCESSOR_CORE: u32 = 0;
        let mut len = 0u32;
        // SAFETY: a null buffer with len 0 asks for the size (the call fails, len is set).
        unsafe {
            GetLogicalProcessorInformationEx(
                RELATION_PROCESSOR_CORE,
                std::ptr::null_mut(),
                &mut len,
            )
        };
        if len == 0 {
            return (None, None);
        }
        let mut buf = vec![0u8; len as usize];
        // SAFETY: buf holds len bytes.
        if unsafe {
            GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr(), &mut len)
        } == 0
        {
            return (None, None);
        }
        // SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX: u32 Relationship, u32 Size, then
        // PROCESSOR_RELATIONSHIP { u8 Flags, u8 EfficiencyClass, ... }
        let mut classes = Vec::new();
        let mut off = 0usize;
        while off + 10 <= len as usize {
            let size = u32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap()) as usize;
            if size == 0 {
                break;
            }
            classes.push(buf[off + 9]);
            off += size;
        }
        if classes.is_empty() {
            return (None, None);
        }
        let top = *classes.iter().max().unwrap();
        let perf = classes.iter().filter(|&&c| c == top).count();
        (Some(classes.len()), (perf < classes.len()).then_some(perf))
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use std::ffi::CString;
    extern "C" {
        fn sysctlbyname(
            name: *const std::os::raw::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *mut std::ffi::c_void,
            newlen: usize,
        ) -> i32;
    }

    pub(super) fn sysctl_u32(name: &str) -> Option<u32> {
        let n = CString::new(name).ok()?;
        let mut v = 0u32;
        let mut len = std::mem::size_of::<u32>();
        // SAFETY: v / len describe a 4-byte buffer.
        let r = unsafe {
            sysctlbyname(
                n.as_ptr(),
                (&mut v as *mut u32).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (r == 0).then_some(v)
    }

    pub(super) fn sysctl_string(name: &str) -> Option<String> {
        let n = CString::new(name).ok()?;
        let mut len = 0usize;
        // SAFETY: a null buffer asks for the length.
        let r = unsafe {
            sysctlbyname(
                n.as_ptr(),
                std::ptr::null_mut(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if r != 0 || len == 0 {
            return None;
        }
        let mut b = vec![0u8; len];
        // SAFETY: b holds len bytes.
        let r = unsafe {
            sysctlbyname(
                n.as_ptr(),
                b.as_mut_ptr().cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if r != 0 {
            return None;
        }
        let s = String::from_utf8_lossy(&b[..len]);
        let s = s.trim_matches(char::from(0)).trim();
        (!s.is_empty()).then(|| s.to_string())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn detects_something() {
        let h = super::detect();
        eprintln!("{}", h.summary());
        assert!(h.logical >= 1 && !h.name.is_empty());
        if let Some(p) = h.physical {
            assert!(p >= 1 && p <= h.logical);
        }
    }
}
