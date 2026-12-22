//! GPU detection and reservation.
//! NodeMon uses the GPU that is actually present. A failed detection does not invent a device.
//! The configured reservation is a cap. Memory already used by other programs is not available.

use anyhow::{bail, Result};
use std::process::Command;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuInfo {
    pub name: String,
    pub total_mb: u32,
    pub free_mb: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuReservation {
    pub name: String,
    pub total_mb: u32,
    pub free_mb: u32,
    pub reserved_mb: u32,
    pub used_reserved_mb: u32,
}

impl GpuReservation {
    pub fn cpu() -> Self {
        Self {
            name: "cpu".into(),
            total_mb: 0,
            free_mb: 0,
            reserved_mb: 0,
            used_reserved_mb: 0,
        }
    }

    pub fn free_reserved_mb(&self) -> u32 {
        self.reserved_mb.saturating_sub(self.used_reserved_mb)
    }

    pub fn usable(&self) -> bool {
        self.reserved_mb > 0 && self.name != "cpu"
    }
}

/// Detect the NVIDIA GPU with nvidia-smi. Returns None when the tool is missing or reports nothing.
pub fn detect() -> Option<GpuInfo> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    parse_smi(&String::from_utf8_lossy(&out.stdout))
}

/// Parse one `nvidia-smi` CSV line: name, total MiB, free MiB.
pub fn parse_smi(text: &str) -> Option<GpuInfo> {
    let line = text.lines().map(str::trim).find(|l| !l.is_empty())?;
    let mut parts = line.split(',').map(str::trim);
    let name = parts.next()?.to_string();
    let total_mb: u32 = parts.next()?.parse().ok()?;
    let free_mb: u32 = parts.next()?.parse().ok()?;
    if name.is_empty() || total_mb == 0 {
        return None;
    }
    Some(GpuInfo {
        name,
        free_mb: free_mb.min(total_mb),
        total_mb,
    })
}

/// Configured reservation is a cap. The reservation cannot exceed free VRAM.
pub fn reserve(configured_cap_mb: u32, detected: Option<&GpuInfo>) -> GpuReservation {
    let Some(gpu) = detected else {
        return GpuReservation::cpu();
    };
    if configured_cap_mb == 0 || gpu.free_mb == 0 {
        return GpuReservation {
            name: gpu.name.clone(),
            total_mb: gpu.total_mb,
            free_mb: gpu.free_mb,
            reserved_mb: 0,
            used_reserved_mb: 0,
        };
    }
    GpuReservation {
        name: gpu.name.clone(),
        total_mb: gpu.total_mb,
        free_mb: gpu.free_mb,
        reserved_mb: configured_cap_mb.min(gpu.free_mb),
        used_reserved_mb: 0,
    }
}

pub fn detect_reservation(configured_cap_mb: u32) -> GpuReservation {
    let detected = detect();
    reserve(configured_cap_mb, detected.as_ref())
}

/// Reservation for this machine. A CPU seed, or a zero cap, keeps reserved VRAM at 0.
pub fn local_reservation(cfg: &crate::config::Config) -> GpuReservation {
    if cfg.resources.cpu_seed {
        return GpuReservation::cpu();
    }
    detect_reservation(cfg.resources.reserved_vram_mb)
}

/// CUDA execution is available only when a device and the driver library are both present.
pub fn cuda_ready() -> bool {
    cuda::context().is_some()
}

pub fn gemv_cuda(
    ggml_type: u32,
    weights: &[u8],
    n_in: usize,
    n_out: usize,
    row_bytes: usize,
    x: &[f32],
    out: &mut [f32],
    reserved_mb: u32,
) -> Result<()> {
    let need = weights.len() as u64 + (x.len() as u64 + n_out as u64) * 4;
    if reserved_mb == 0 || need > reserved_mb as u64 * 1024 * 1024 {
        bail!("GPU allocation is outside the reserved VRAM");
    }
    if ggml_type == crate::quant::GGML_F32 {
        return cuda::gemv(ggml_type, weights, n_in, n_out, row_bytes, x, out);
    }
    // Quantized rows are expanded with the same dequantizer as the CPU path, then the
    // row dot runs on the GPU. A failed launch returns an error and the caller stays on the CPU.
    let mut row = vec![0f32; n_in];
    for o in 0..n_out {
        let start = o * row_bytes;
        let end = start + row_bytes;
        if end > weights.len() {
            bail!("GPU row {o} is past the stored weights");
        }
        crate::quant::dequant_row(ggml_type, &weights[start..end], n_in, &mut row)?;
        let bytes = unsafe { std::slice::from_raw_parts(row.as_ptr() as *const u8, row.len() * 4) };
        let mut one = [0f32; 1];
        let row_need = (n_in as u64) * 4 + (x.len() as u64) * 4 + 4;
        if row_need > reserved_mb as u64 * 1024 * 1024 {
            bail!("GPU row allocation is outside the reserved VRAM");
        }
        cuda::gemv(crate::quant::GGML_F32, bytes, n_in, 1, n_in * 4, x, &mut one)?;
        out[o] = one[0];
    }
    Ok(())
}

mod cuda {
    use super::*;
    use libloading::Library;
    use std::ffi::CString;
    use std::os::raw::{c_char, c_int, c_uint, c_void};
    use std::sync::Mutex;

    type CuDevice = c_int;
    type CuContext = *mut c_void;
    type CuModule = *mut c_void;
    type CuFunction = *mut c_void;
    type CuDevicePtr = u64;

    struct Cuda {
        _lib: Library,
        ctx: CuContext,
        func: CuFunction,
        memcpy_htod: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> c_int,
        memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> c_int,
        mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> c_int,
        mem_free: unsafe extern "C" fn(CuDevicePtr) -> c_int,
        launch: unsafe extern "C" fn(
            CuFunction,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            *mut c_void,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> c_int,
        sync: unsafe extern "C" fn() -> c_int,
    }

    // The CUDA context is created once and used behind the mutex.
    unsafe impl Send for Cuda {}

    static CUDA: Mutex<Option<Option<Cuda>>> = Mutex::new(None);

    pub fn context() -> Option<()> {
        let mut slot = CUDA.lock().ok()?;
        if slot.is_none() {
            *slot = Some(init().ok());
        }
        slot.as_ref().and_then(|c| c.as_ref()).map(|_| ())
    }

    pub fn gemv(
        ggml_type: u32,
        weights: &[u8],
        n_in: usize,
        n_out: usize,
        row_bytes: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        let mut slot = CUDA.lock().map_err(|_| anyhow::anyhow!("cuda lock"))?;
        if slot.is_none() {
            *slot = Some(init().ok());
        }
        let Some(cuda) = slot.as_mut().and_then(|c| c.as_mut()) else {
            bail!("CUDA driver is not available");
        };
        cuda.gemv(ggml_type, weights, n_in, n_out, row_bytes, x, out)
    }

    fn init() -> Result<Cuda> {
        if detect().is_none() {
            bail!("no NVIDIA GPU detected");
        }
        let lib = unsafe {
            Library::new("libcuda.so.1")
                .or_else(|_| Library::new("nvcuda.dll"))
                .or_else(|_| Library::new("libcuda.so"))
        }?;
        unsafe {
            let init: libloading::Symbol<unsafe extern "C" fn(c_uint) -> c_int> = lib.get(b"cuInit")?;
            if init(0) != 0 {
                bail!("cuInit failed");
            }
            let mut count = 0;
            let get_count: libloading::Symbol<unsafe extern "C" fn(*mut c_int) -> c_int> =
                lib.get(b"cuDeviceGetCount")?;
            if get_count(&mut count) != 0 || count < 1 {
                bail!("no CUDA device");
            }
            let mut dev: CuDevice = 0;
            let get: libloading::Symbol<unsafe extern "C" fn(*mut CuDevice, c_int) -> c_int> =
                lib.get(b"cuDeviceGet")?;
            if get(&mut dev, 0) != 0 {
                bail!("cuDeviceGet failed");
            }
            let mut ctx: CuContext = std::ptr::null_mut();
            let ctx_create: libloading::Symbol<unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> c_int> =
                lib.get(b"cuCtxCreate_v2")?;
            if ctx_create(&mut ctx, 0, dev) != 0 {
                bail!("cuCtxCreate failed");
            }
            let mut module: CuModule = std::ptr::null_mut();
            let load: libloading::Symbol<unsafe extern "C" fn(*mut CuModule, *const c_void) -> c_int> =
                lib.get(b"cuModuleLoadData")?;
            let ptx = CString::new(PTX)?;
            if load(&mut module, ptx.as_ptr() as *const c_void) != 0 {
                bail!("CUDA kernel load failed");
            }
            let mut func: CuFunction = std::ptr::null_mut();
            let get_fn: libloading::Symbol<
                unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> c_int,
            > = lib.get(b"cuModuleGetFunction")?;
            let name = CString::new("gemv")?;
            if get_fn(&mut func, module, name.as_ptr()) != 0 {
                bail!("CUDA kernel gemv missing");
            }
            Ok(Cuda {
                memcpy_htod: *lib.get(b"cuMemcpyHtoD_v2")?,
                memcpy_dtoh: *lib.get(b"cuMemcpyDtoH_v2")?,
                mem_alloc: *lib.get(b"cuMemAlloc_v2")?,
                mem_free: *lib.get(b"cuMemFree_v2")?,
                launch: *lib.get(b"cuLaunchKernel")?,
                sync: *lib.get(b"cuCtxSynchronize")?,
                func,
                ctx,
                _lib: lib,
            })
        }
    }

    impl Cuda {
        fn gemv(
            &mut self,
            ggml_type: u32,
            weights: &[u8],
            n_in: usize,
            n_out: usize,
            row_bytes: usize,
            x: &[f32],
            out: &mut [f32],
        ) -> Result<()> {
            let _ = self.ctx;
            unsafe {
                let mut w_ptr = 0;
                let mut x_ptr = 0;
                let mut y_ptr = 0;
                if (self.mem_alloc)(&mut w_ptr, weights.len()) != 0
                    || (self.mem_alloc)(&mut x_ptr, x.len() * 4) != 0
                    || (self.mem_alloc)(&mut y_ptr, n_out * 4) != 0
                {
                    bail!("CUDA allocation failed");
                }
                let ok = (self.memcpy_htod)(w_ptr, weights.as_ptr() as *const c_void, weights.len()) == 0
                    && (self.memcpy_htod)(x_ptr, x.as_ptr() as *const c_void, x.len() * 4) == 0;
                if !ok {
                    let _ = (self.mem_free)(w_ptr);
                    let _ = (self.mem_free)(x_ptr);
                    let _ = (self.mem_free)(y_ptr);
                    bail!("CUDA upload failed");
                }
                let mut ty = ggml_type;
                let mut nin = n_in as i32;
                let mut nout = n_out as i32;
                let mut rb = row_bytes as i32;
                let mut params: [*mut c_void; 7] = [
                    &mut w_ptr as *mut _ as *mut c_void,
                    &mut x_ptr as *mut _ as *mut c_void,
                    &mut y_ptr as *mut _ as *mut c_void,
                    &mut ty as *mut _ as *mut c_void,
                    &mut nin as *mut _ as *mut c_void,
                    &mut nout as *mut _ as *mut c_void,
                    &mut rb as *mut _ as *mut c_void,
                ];
                let block = 128u32;
                let grid = (n_out as u32).div_ceil(block);
                let launched = (self.launch)(
                    self.func,
                    grid,
                    1,
                    1,
                    block,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                );
                let synced = (self.sync)();
                let copied = (self.memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, y_ptr, n_out * 4);
                let _ = (self.mem_free)(w_ptr);
                let _ = (self.mem_free)(x_ptr);
                let _ = (self.mem_free)(y_ptr);
                if launched != 0 || synced != 0 || copied != 0 {
                    bail!("CUDA gemv failed");
                }
            }
            if out.iter().any(|v| !v.is_finite()) {
                bail!("CUDA gemv does not support ggml type {ggml_type}");
            }
            Ok(())
        }
    }

    // One thread computes one output row. Only F32 rows run in this kernel.
    // Quantized rows are expanded on the host with the CPU dequantizer, then dotted here.
    const PTX: &str = r#"
.version 7.0
.target sm_52
.address_size 64

.visible .entry gemv(
    .param .u64 gemv_w,
    .param .u64 gemv_x,
    .param .u64 gemv_y,
    .param .u32 gemv_ty,
    .param .u32 gemv_nin,
    .param .u32 gemv_nout,
    .param .u32 gemv_rb
)
{
    .reg .u32 %r<32>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<8>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [gemv_w];
    ld.param.u64 %rd2, [gemv_x];
    ld.param.u64 %rd3, [gemv_y];
    ld.param.u32 %r1, [gemv_ty];
    ld.param.u32 %r2, [gemv_nin];
    ld.param.u32 %r3, [gemv_nout];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6;
    setp.ge.u32 %p1, %r7, %r3;
    @%p1 bra DONE;

    // Only F32 rows are evaluated in this kernel entry. Other types return to the CPU path
    // by writing a NaN sentinel that the host rejects.
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra UNSUPPORTED;

    mul.wide.u32 %rd4, %r7, %r2;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd1, %rd4;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r8, 0;
LOOP:
    setp.ge.u32 %p3, %r8, %r2;
    @%p3 bra STORE;
    mul.wide.u32 %rd6, %r8, 4;
    add.u64 %rd7, %rd5, %rd6;
    add.u64 %rd8, %rd2, %rd6;
    ld.global.f32 %f2, [%rd7];
    ld.global.f32 %f3, [%rd8];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r8, %r8, 1;
    bra LOOP;
STORE:
    mul.wide.u32 %rd9, %r7, 4;
    add.u64 %rd10, %rd3, %rd9;
    st.global.f32 [%rd10], %f1;
    bra DONE;
UNSUPPORTED:
    mul.wide.u32 %rd9, %r7, 4;
    add.u64 %rd10, %rd3, %rd9;
    mov.f32 %f1, 0f7fc00000;
    st.global.f32 [%rd10], %f1;
DONE:
    ret;
}
"#;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_failure_does_not_invent_a_gpu() {
        assert!(parse_smi("").is_none());
        assert!(parse_smi("NVIDIA-SMI has failed").is_none());
        let reserved = reserve(16_384, None);
        assert_eq!(reserved, GpuReservation::cpu());
        assert!(!reserved.usable());
    }

    #[test]
    fn reservation_shrinks_to_free_vram() {
        let gpu = parse_smi("Example NVIDIA GPU, 24576, 6000\n").unwrap();
        assert_eq!(gpu.free_mb, 6000);
        let reserved = reserve(16_384, Some(&gpu));
        assert_eq!(reserved.reserved_mb, 6000);
        assert_eq!(reserved.total_mb, 24576);
        assert_eq!(reserved.name, "Example NVIDIA GPU");
        assert!(reserved.usable());
    }

    #[test]
    fn machine_with_no_usable_reservation_stays_on_cpu() {
        let gpu = parse_smi("Example NVIDIA GPU, 24576, 0\n").unwrap();
        let reserved = reserve(16_384, Some(&gpu));
        assert_eq!(reserved.reserved_mb, 0);
        assert!(!reserved.usable());
        let none = detect_reservation(16_384);
        if detect().is_none() {
            assert_eq!(none.reserved_mb, 0);
            assert!(!cuda_ready());
        }
        let mut cpu_cfg = crate::config::Config::loopback(std::env::temp_dir().join("tai-gpu-cpu"));
        cpu_cfg.resources.cpu_seed = true;
        cpu_cfg.resources.reserved_vram_mb = 16_384;
        let cpu = local_reservation(&cpu_cfg);
        assert_eq!(cpu.reserved_mb, 0);
        assert!(!cpu.usable());
    }

    #[test]
    fn configured_reservation_is_a_cap_when_free_vram_is_larger() {
        let gpu = parse_smi("Example NVIDIA GPU, 24576, 20000\n").unwrap();
        let reserved = reserve(16_384, Some(&gpu));
        assert_eq!(reserved.reserved_mb, 16_384);
        assert_eq!(reserved.free_reserved_mb(), 16_384);
    }
}
