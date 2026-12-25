//! Private, thread-affine CUDA Driver session for fixed AOT fixtures.
//! Handles never escape the session. All work is on one explicit stream; cleanup
//! synchronizes before destroying graphs/modules or freeing device allocations.
use crate::artifact::{Argument, Dtype, Kernel, Loaded, Result};
use libloading::Library;
use serde::Serialize;
use std::{
    collections::BTreeMap,
    ffi::{CString, c_void},
    ptr,
    time::Instant,
};
pub(crate) mod experts;
mod kernels;
mod sequence;
pub(crate) mod snapshot;
mod state_table;
mod transfers;
mod virtual_memory;
use super::arena as weight_arena;
mod weight_upload;
pub(crate) use cudarc::driver::sys;
pub(crate) type Handle = sys::CUgraphExec;

pub(crate) struct Driver {
    _library: Library,
    version: i32,
}
impl Driver {
    pub(crate) fn load() -> Result<Self> {
        // SAFETY: Loading the installed CUDA driver; retaining it for the session.
        let library = unsafe { Library::new("libcuda.so.1") }.map_err(|e| e.to_string())?;
        // SAFETY: The dynamic symbol has the CUDA Driver ABI and the library is live.
        let version = unsafe {
            library.get::<unsafe extern "C" fn(*mut i32) -> sys::CUresult>(b"cuDriverGetVersion\0")
        }
        .map_err(|e| e.to_string())?;
        let mut driver_version = 0;
        // SAFETY: The driver writes to a live CUDA version output.
        let status = unsafe { version(&mut driver_version) };
        check(status, "cuDriverGetVersion")?;
        Ok(Self {
            _library: library,
            version: driver_version,
        })
    }
}
pub(crate) fn check(code: sys::CUresult, operation: &str) -> Result<()> {
    if code == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        crate::error::record_cuda(code as i32);
        Err(format!("{operation}: CUDA error {}", code as i32))
    }
}

pub fn inspect() -> Result<super::Inventory> {
    let _driver = Driver::load()?;
    let mut count = 0;
    // SAFETY: The driver library remains loaded. These calls query
    // inventory without retaining contexts, allocating memory, or launching work.
    unsafe {
        check(sys::cuInit(0), "CUDA discovery")?;
        check(sys::cuDeviceGetCount(&mut count), "CUDA device count")?;
    }
    let mut compatible = false;
    if count > 0 {
        let (mut device, mut major, mut minor) = (0, 0, 0);
        // SAFETY: Device zero is the current model provider's selected device.
        // These calls only query attributes into live scalar outputs.
        unsafe {
            check(sys::cuDeviceGet(&mut device, 0), "CUDA discovery device")?;
            check(
                sys::cuDeviceGetAttribute(
                    &mut major,
                    sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    device,
                ),
                "CUDA discovery SM major",
            )?;
            check(
                sys::cuDeviceGetAttribute(
                    &mut minor,
                    sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    device,
                ),
                "CUDA discovery SM minor",
            )?;
        }
        compatible =
            orinfer_model_sdk::device::Target::cuda_supported(std::env::consts::ARCH, major, minor);
    }
    Ok(super::Inventory {
        backend: orinfer_model_sdk::device::Backend::Cuda,
        host_arch: std::env::consts::ARCH.into(),
        device_count: count.try_into().map_err(|_| "Negative CUDA device count")?,
        soc: None,
        runtime_library: "libcuda.so.1".into(),
        api_symbols: vec![],
        model_execution_available: compatible,
    })
}

#[cfg(test)]
use crate::backend::values::half_to_float;
pub use orinfer_model_sdk::device::DeviceInfo;
#[derive(Debug, Serialize)]
pub struct RunReport {
    pub manifest_sha256: String,
    pub device: DeviceInfo,
    pub buffer_bytes: usize,
    pub artifact_validation_s: f64,
    pub device_load_s: f64,
    pub first_launch_wall_s: f64,
    pub graph_capture_s: f64,
    pub hot_graph_cuda_event_ms: f32,
    pub relative_l2: f64,
    pub max_abs_error: f64,
    pub changed_input_replay_verified: bool,
    pub output_poisoning_replay_verified: bool,
    pub output_elements: usize,
    pub repetitions: u32,
    pub scope: &'static str,
}

pub(crate) const HOT_FIXED_L2_THRESHOLD: usize = 256 * 1024;

/// Computes `(persisting_bytes, window_bytes, hit_ratio)` for the SM80+ L2
/// access-policy window over the contiguous hot fixed-arena prefix.
///
/// Caps persisting L2 set-aside at half the hardware maximum (1.375 MiB on
/// Orin's 4 MiB L2) so at least half of L2 stays available for streaming
/// weights and KV tiles.
pub(crate) fn l2_persistence_window(
    hot_bytes: usize,
    max_persisting: usize,
    max_window: usize,
) -> Option<(usize, usize, f32)> {
    let cap = max_persisting / 2;
    if hot_bytes == 0 || cap == 0 || max_window == 0 {
        return None;
    }
    let window_bytes = hot_bytes.min(max_window);
    let persisting_bytes = window_bytes.min(cap);
    let hit_ratio = (persisting_bytes as f32 / window_bytes as f32).clamp(0.0, 1.0);
    Some((persisting_bytes, window_bytes, hit_ratio))
}

// Raw handles make this private owner !Send/!Sync. No CUDA context or allocation
// is borrowed by outside code, and all resources belong to the retained context.
pub(crate) struct Session {
    pub(crate) owner: orinfer_model_sdk::device::DeviceOwner,
    pub(crate) driver: Driver,
    pub(crate) device: i32,
    pub(crate) integrated: bool,
    pub(crate) vmm_granularity: std::cell::Cell<usize>,
    pub(crate) previous: sys::CUcontext,
    pub(crate) retained: bool,
    pub(crate) l2_persisting: bool,
    pub(crate) stream: sys::CUstream,
    pub(crate) buffers: Vec<u64>,
    pub(crate) weight_arenas: std::cell::RefCell<Vec<u64>>,
    pub(crate) virtual_buffers: std::cell::RefCell<virtual_memory::Reservations>,
    pub(crate) workspace_buffers: std::cell::RefCell<virtual_memory::Reservations>,
    pub(crate) expert_buffers: std::cell::RefCell<virtual_memory::Reservations>,
    pub(crate) snapshot_allocations:
        std::cell::RefCell<Vec<std::rc::Rc<super::snapshot::Allocation>>>,
    pub(crate) prefix_buffers: std::cell::RefCell<virtual_memory::Reservations>,
    pub(crate) modules: std::cell::RefCell<Vec<sys::CUmodule>>,
    pub(crate) events: Vec<sys::CUevent>,
    pub(crate) graph: sys::CUgraph,
    pub(crate) exec: Handle,
    pub(crate) graphs: std::cell::RefCell<Vec<(sys::CUgraph, Handle)>>,
    pub(crate) capturing: bool,
    pub(crate) parallel_handles:
        std::cell::RefCell<Option<(sys::CUstream, sys::CUevent, sys::CUevent)>>,
    transfers: std::cell::RefCell<transfers::Transfers>,
}
impl Session {
    pub(crate) fn new(driver: Driver) -> Self {
        Self {
            owner: orinfer_model_sdk::device::DeviceOwner::new(
                orinfer_model_sdk::device::Backend::Cuda,
                0,
            ),
            driver,
            device: 0,
            integrated: false,
            vmm_granularity: std::cell::Cell::new(0),
            previous: ptr::null_mut(),
            retained: false,
            l2_persisting: false,
            stream: ptr::null_mut(),
            buffers: vec![],
            weight_arenas: Default::default(),
            virtual_buffers: Default::default(),
            workspace_buffers: Default::default(),
            expert_buffers: Default::default(),
            prefix_buffers: Default::default(),
            snapshot_allocations: Default::default(),
            modules: Default::default(),
            events: vec![],
            graph: ptr::null_mut(),
            exec: ptr::null_mut(),
            graphs: Default::default(),
            capturing: false,
            parallel_handles: Default::default(),
            transfers: Default::default(),
        }
    }
    pub(crate) fn configure_l2_persistence(&mut self, base: u64, hot_bytes: usize) -> Result<()> {
        if base == 0 || hot_bytes == 0 || self.stream.is_null() {
            return Ok(());
        }
        let (mut max_persisting, mut max_window) = (0, 0);
        // SAFETY: Active device and stream are owned by this session. Querying
        // attributes writes scalar locals; unsupported GPUs return 0 or
        // CUDA_ERROR_NOT_SUPPORTED and leave the default L2 policy untouched.
        unsafe {
            let status_p = sys::cuDeviceGetAttribute(
                &mut max_persisting,
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
                self.device,
            );
            let status_w = sys::cuDeviceGetAttribute(
                &mut max_window,
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
                self.device,
            );
            if status_p != sys::CUresult::CUDA_SUCCESS
                || status_w != sys::CUresult::CUDA_SUCCESS
                || max_persisting <= 0
                || max_window <= 0
            {
                return Ok(());
            }
            let Some((persisting_bytes, window_bytes, hit_ratio)) =
                l2_persistence_window(hot_bytes, max_persisting as usize, max_window as usize)
            else {
                return Ok(());
            };
            let limit_status = sys::cuCtxSetLimit(
                sys::CUlimit::CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
                persisting_bytes,
            );
            if limit_status == sys::CUresult::CUDA_ERROR_NOT_SUPPORTED {
                return Ok(());
            }
            check(limit_status, "configure persisting L2 cache size")?;
            let attr = sys::CUstreamAttrValue {
                accessPolicyWindow: sys::CUaccessPolicyWindow {
                    base_ptr: base as *mut c_void,
                    num_bytes: window_bytes,
                    hitRatio: hit_ratio,
                    hitProp: sys::CUaccessProperty::CU_ACCESS_PROPERTY_PERSISTING,
                    missProp: sys::CUaccessProperty::CU_ACCESS_PROPERTY_NORMAL,
                },
            };
            let attr_status = sys::cuStreamSetAttribute(
                self.stream,
                sys::CUstreamAttrID::CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                &attr,
            );
            if attr_status != sys::CUresult::CUDA_SUCCESS {
                let _ = sys::cuCtxSetLimit(sys::CUlimit::CU_LIMIT_PERSISTING_L2_CACHE_SIZE, 0);
                check(attr_status, "configure L2 access policy window")?;
            }
            self.l2_persisting = true;
        }
        Ok(())
    }
    pub(crate) fn cleanup(&mut self) -> Result<()> {
        let mut errors = vec![];
        let mut record = |code, op| {
            if let Err(e) = check(code, op) {
                errors.push(e)
            }
        };
        // SAFETY: These handles are solely owned by this session on this thread.
        // End failed captures before syncing. Work finishes before allocations,
        // modules and the retained context are released. Fields are cleared even
        // on CUDA errors to prevent double destruction in Drop.
        unsafe {
            if self.capturing {
                record(
                    sys::cuStreamEndCapture(self.stream, &mut self.graph),
                    "cleanup end capture",
                );
                self.capturing = false;
            }
            if !self.stream.is_null() {
                let completed = sys::cuStreamSynchronize(self.stream);
                record(completed, "cleanup stream synchronize");
                if completed == sys::CUresult::CUDA_SUCCESS {
                    for (code, operation) in self.transfers.get_mut().release() {
                        record(code, operation);
                    }
                }
            }
            if !self.exec.is_null() {
                record(sys::cuGraphExecDestroy(self.exec), "destroy graph exec");
                self.exec = ptr::null_mut();
            }
            if !self.graph.is_null() {
                record(sys::cuGraphDestroy(self.graph), "destroy graph");
                self.graph = ptr::null_mut();
            }
            for (graph, exec) in self.graphs.get_mut().drain(..) {
                if !exec.is_null() {
                    record(sys::cuGraphExecDestroy(exec), "destroy model graph exec");
                }
                record(sys::cuGraphDestroy(graph), "destroy model graph");
            }
            if let Some((stream, fork, join)) = self.parallel_handles.get_mut().take() {
                record(sys::cuStreamSynchronize(stream), "sync branch stream");
                record(sys::cuEventDestroy_v2(fork), "destroy fork event");
                record(sys::cuEventDestroy_v2(join), "destroy join event");
                record(sys::cuStreamDestroy_v2(stream), "destroy branch stream");
            }
            for event in self.events.drain(..) {
                record(sys::cuEventDestroy_v2(event), "destroy event");
            }
            for (_, mut buffer) in std::mem::take(self.virtual_buffers.get_mut())
                .into_iter()
                .chain(std::mem::take(self.expert_buffers.get_mut()))
                .chain(std::mem::take(self.workspace_buffers.get_mut()))
                .chain(std::mem::take(self.prefix_buffers.get_mut()))
            {
                if let Err(e) = buffer.release_slabs(&self.driver) {
                    eprintln!("CUDA KV cleanup: {e}");
                }
                if buffer.has_slabs() {
                    continue;
                }
                record(
                    sys::cuMemAddressFree(buffer.address, buffer.bytes),
                    "free KV address reservation",
                );
            }
            for buffer in self
                .buffers
                .drain(..)
                .chain(self.weight_arenas.get_mut().drain(..))
            {
                record(sys::cuMemFree_v2(buffer), "free buffer");
            }
            for module in self.modules.get_mut().drain(..) {
                record(sys::cuModuleUnload(module), "unload module");
            }
            if self.l2_persisting {
                if !self.stream.is_null() {
                    let reset = sys::CUstreamAttrValue {
                        accessPolicyWindow: sys::CUaccessPolicyWindow {
                            base_ptr: ptr::null_mut(),
                            num_bytes: 0,
                            hitRatio: 0.0,
                            hitProp: sys::CUaccessProperty::CU_ACCESS_PROPERTY_NORMAL,
                            missProp: sys::CUaccessProperty::CU_ACCESS_PROPERTY_NORMAL,
                        },
                    };
                    record(
                        sys::cuStreamSetAttribute(
                            self.stream,
                            sys::CUstreamAttrID::CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                            &reset,
                        ),
                        "reset L2 access policy window",
                    );
                }
                record(
                    sys::cuCtxResetPersistingL2Cache(),
                    "reset persisting L2 cache",
                );
                record(
                    sys::cuCtxSetLimit(sys::CUlimit::CU_LIMIT_PERSISTING_L2_CACHE_SIZE, 0),
                    "reset persisting L2 cache limit",
                );
                self.l2_persisting = false;
            }
            if !self.stream.is_null() {
                record(sys::cuStreamDestroy_v2(self.stream), "destroy stream");
                self.stream = ptr::null_mut();
            }
            if self.retained {
                record(
                    sys::cuDevicePrimaryCtxRelease_v2(self.device),
                    "release primary context",
                );
                self.retained = false;
                record(sys::cuCtxSetCurrent(self.previous), "restore prior context");
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors.join("; "))
        }
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        if let Err(e) = self.cleanup() {
            eprintln!("CUDA cleanup: {e}");
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Value {
    Pointer(u64),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F32(f32),
}
impl Value {
    fn address(&mut self) -> *mut c_void {
        match self {
            Self::Pointer(v) | Self::U64(v) => (v as *mut u64).cast(),
            Self::I32(v) => (v as *mut i32).cast(),
            Self::U32(v) => (v as *mut u32).cast(),
            Self::I64(v) => (v as *mut i64).cast(),
            Self::F32(v) => (v as *mut f32).cast(),
        }
    }
}
pub(crate) struct Launch<'a> {
    spec: &'a Kernel,
    function: sys::CUfunction,
    values: Vec<Value>,
}
impl Launch<'_> {
    fn execute(&mut self, driver: &Driver, stream: sys::CUstream) -> Result<()> {
        launch_kernel(self.spec, self.function, &mut self.values, driver, stream)
    }
}

fn launch_kernel(
    k: &Kernel,
    function: sys::CUfunction,
    values: &mut [Value],
    _driver: &Driver,
    stream: sys::CUstream,
) -> Result<()> {
    let mut args: Vec<*mut c_void> = values.iter_mut().map(Value::address).collect();
    // SAFETY: Values remain at stable Vec addresses until cuLaunchKernel has
    // copied each parameter. Device pointers refer to live session buffers;
    // generated ABI order/types are supplied by the verified manifest.
    // The module and explicit stream outlive all queued/captured work.
    unsafe {
        check(
            sys::cuLaunchKernel(
                function,
                k.grid[0],
                k.grid[1],
                k.grid[2],
                k.block[0],
                k.block[1],
                k.block[2],
                k.shared_memory_bytes,
                stream,
                args.as_mut_ptr(),
                ptr::null_mut(),
            ),
            &format!("launch {}", k.name),
        )
    }
}

pub(crate) use crate::backend::floats;
fn errors(output: &[f32], reference: &[f32]) -> Result<(f64, f64)> {
    let (mut sum, mut norm, mut maximum) = (0f64, 0f64, 0f64);
    for (&a, &b) in output.iter().zip(reference) {
        if !a.is_finite() || !b.is_finite() {
            return Err("Nonfinite projection/reference output".into());
        }
        let d = f64::from(a) - f64::from(b);
        sum += d * d;
        norm += f64::from(b).powi(2);
        maximum = maximum.max(d.abs());
    }
    Ok(((sum / norm.max(1e-60)).sqrt(), maximum))
}

pub fn run(x: Loaded) -> Result<RunReport> {
    let started = Instant::now();
    let mut s = Session::new(Driver::load()?);
    let (mut major, mut minor, mut total) = (0, 0, 0usize);
    let mut name = [0u8; 256];
    let mut device_buffers = BTreeMap::new();
    let mut launches = vec![];
    // SAFETY: All output pointers below refer to initialized host locals, all
    // byte copies use validated exact buffer sizes. Driver handles are registered
    // immediately in Session for cleanup on every early return. The session is
    // thread-affine and the primary context remains current for its entire life.
    unsafe {
        check(sys::cuInit(0), "cuInit")?;
        check(sys::cuDeviceGet(&mut s.device, 0), "cuDeviceGet")?;
        check(
            sys::cuDeviceGetAttribute(
                &mut major,
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                s.device,
            ),
            "SM major",
        )?;
        check(
            sys::cuDeviceGetAttribute(
                &mut minor,
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                s.device,
            ),
            "SM minor",
        )?;
        if [major, minor] != [8, 7] {
            return Err(format!("Expected SM87, got {major}.{minor}"));
        }
        check(
            sys::cuDeviceGetName(name.as_mut_ptr().cast(), 256, s.device),
            "device name",
        )?;
        check(
            sys::cuDeviceTotalMem_v2(&mut total, s.device),
            "total device memory",
        )?;
        check(
            sys::cuCtxGetCurrent(&mut s.previous),
            "get previous context",
        )?;
        let mut context = ptr::null_mut();
        check(
            sys::cuDevicePrimaryCtxRetain(&mut context, s.device),
            "retain primary context",
        )?;
        s.retained = true;
        check(sys::cuCtxSetCurrent(context), "set current context")?;
        check(
            sys::cuStreamCreate(&mut s.stream, 1),
            "create nonblocking stream",
        )?;
        let (mut free, mut available_total) = (0usize, 0usize);
        check(
            sys::cuMemGetInfo_v2(&mut free, &mut available_total),
            "free device memory",
        )?;
        if x.buffer_bytes > free {
            return Err(format!(
                "Fixture needs {} bytes; CUDA reports {free} free",
                x.buffer_bytes
            ));
        }
        for b in &x.manifest.buffers {
            let bytes = b.bytes()?;
            let mut address = 0;
            check(
                sys::cuMemAlloc_v2(&mut address, bytes),
                &format!("allocate {}", b.name),
            )?;
            s.buffers.push(address);
            if address % b.alignment != 0 {
                return Err(format!("{} allocation alignment mismatch", b.name));
            }
            if let Some(id) = &b.data {
                check(
                    sys::cuMemcpyHtoD_v2(address, x.files[&id.key()].as_ptr().cast(), bytes),
                    &format!("upload {}", b.name),
                )?
            } else {
                check(
                    sys::cuMemsetD8Async(address, 0, bytes, s.stream),
                    &format!("initialize {}", b.name),
                )?
            }
            device_buffers.insert(b.name.clone(), address);
        }
        for k in &x.manifest.kernels {
            let mut module = ptr::null_mut();
            let image = &x.files[&k.module.key()];
            if !image.starts_with(b"\x7fELF") {
                return Err("Fixture runner requires a cubin ELF module".into());
            }
            check(
                sys::cuModuleLoadData(&mut module, image.as_ptr().cast()),
                &format!("load {}", k.name),
            )?;
            s.modules.borrow_mut().push(module);
            let symbol = CString::new(k.symbol.as_str()).map_err(|e| e.to_string())?;
            let mut function = ptr::null_mut();
            check(
                sys::cuModuleGetFunction(&mut function, module, symbol.as_ptr()),
                &format!("find {}", k.symbol),
            )?;
            let (mut maxthreads, mut staticsmem, mut maxshared) = (0, 0, 0);
            check(
                sys::cuFuncGetAttribute(
                    &mut maxthreads,
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                    function,
                ),
                "function max threads",
            )?;
            check(
                sys::cuFuncGetAttribute(
                    &mut staticsmem,
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                    function,
                ),
                "function static shared memory",
            )?;
            check(
                sys::cuDeviceGetAttribute(
                    &mut maxshared,
                    sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                    s.device,
                ),
                "device shared memory limit",
            )?;
            if k.block.iter().product::<u32>() > maxthreads as u32
                || u64::from(k.shared_memory_bytes) + staticsmem as u64 > maxshared as u64
            {
                return Err(format!(
                    "{} exceeds actual function/device resources",
                    k.name
                ));
            }
            for axis in 0..3 {
                let (mut maxblock, mut maxgrid) = (0, 0);
                check(
                    sys::cuDeviceGetAttribute(
                        &mut maxblock,
                        [
                            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X,
                            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y,
                            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z,
                        ][axis],
                        s.device,
                    ),
                    "block dimension limit",
                )?;
                check(
                    sys::cuDeviceGetAttribute(
                        &mut maxgrid,
                        [
                            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y,
                            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z,
                        ][axis],
                        s.device,
                    ),
                    "grid dimension limit",
                )?;
                if k.block[axis] > maxblock as u32 || k.grid[axis] > maxgrid as u32 {
                    return Err("Launch dimensions exceed device limits".into());
                }
            }
            let mut default_shared = 0;
            check(
                sys::cuDeviceGetAttribute(
                    &mut default_shared,
                    sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                    s.device,
                ),
                "default shared memory limit",
            )?;
            if k.shared_memory_bytes == 0 && staticsmem == 0 {
                check(
                    sys::cuFuncSetAttribute(
                        function,
                        sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                        sys::CUshared_carveout::CU_SHAREDMEM_CARVEOUT_MAX_L1 as i32,
                    ),
                    "prefer max L1 cache carveout",
                )?;
            } else if u64::from(k.shared_memory_bytes) + staticsmem as u64 > default_shared as u64 {
                check(
                    sys::cuFuncSetAttribute(
                        function,
                        sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        k.shared_memory_bytes as i32,
                    ),
                    "opt-in dynamic shared memory",
                )?
            }
            let values = k
                .args
                .iter()
                .map(|a| match a {
                    Argument::Buffer { name } => Value::Pointer(device_buffers[name]),
                    Argument::BufferSlice { name, offset } => {
                        Value::Pointer(device_buffers[name] + *offset as u64)
                    }
                    Argument::I32 { value } => Value::I32(*value),
                    Argument::U32 { value } => Value::U32(*value),
                    Argument::I64 { value } => Value::I64(*value),
                    Argument::U64 { value } => Value::U64(*value),
                    Argument::F32 { value } => Value::F32(*value),
                })
                .collect();
            launches.push(Launch {
                spec: k,
                function,
                values,
            });
        }
    }
    // Pageable host uploads use the synchronous Driver API; finish all loader
    // transfers before consuming them on the nonblocking execution stream.
    // SAFETY: The session owns the current context and all uploaded allocations.
    unsafe {
        check(sys::cuCtxSynchronize(), "finish loader transfers")?;
    }
    let load_s = started.elapsed().as_secs_f64();
    let first = Instant::now();
    for l in &mut launches {
        l.execute(&s.driver, s.stream)?;
    }
    // SAFETY: The same stream and allocations remain live until cleanup, copies
    // below run only after explicit stream synchronization. Capture records the
    // immutable allocations/ABI values; input changes alter data, never addresses.
    unsafe {
        check(
            sys::cuStreamSynchronize(s.stream),
            "first launch synchronize",
        )?;
        let first_launch_wall_s = first.elapsed().as_secs_f64();
        let output_spec = x
            .manifest
            .buffers
            .iter()
            .find(|b| b.name == x.manifest.validation.output)
            .unwrap();
        let output = device_buffers[&output_spec.name];
        let mut expected = vec![0u8; output_spec.bytes()?];
        check(
            sys::cuMemcpyDtoH_v2(expected.as_mut_ptr().cast(), output, expected.len()),
            "download first output",
        )?;
        let reference = floats(&x.files[&x.manifest.validation.reference.key()], Dtype::F32);
        let (relative_l2, max_abs_error) =
            errors(&floats(&expected, output_spec.dtype), &reference)?;
        if relative_l2 > x.manifest.validation.relative_l2_tolerance {
            return Err(format!(
                "Projection relative L2 {relative_l2} exceeds {}",
                x.manifest.validation.relative_l2_tolerance
            ));
        }
        let capture = Instant::now();
        check(
            sys::cuStreamBeginCapture_v2(
                s.stream,
                sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            ),
            "begin thread-local capture",
        )?;
        s.capturing = true;
        for l in &mut launches {
            l.execute(&s.driver, s.stream)?;
        }
        let code = sys::cuStreamEndCapture(s.stream, &mut s.graph);
        s.capturing = false;
        check(code, "end capture")?;
        check(
            sys::cuGraphInstantiateWithFlags(&mut s.exec, s.graph, 0),
            "instantiate graph",
        )?;
        let graph_capture_s = capture.elapsed().as_secs_f64();
        let mut observed = vec![0u8; expected.len()];
        check(
            sys::cuMemsetD8Async(output, 255, expected.len(), s.stream),
            "poison output",
        )?;
        check(
            sys::cuGraphLaunch(s.exec, s.stream),
            "replay poisoned output",
        )?;
        check(sys::cuStreamSynchronize(s.stream), "replay synchronize")?;
        check(
            sys::cuMemcpyDtoH_v2(observed.as_mut_ptr().cast(), output, observed.len()),
            "download replay",
        )?;
        if expected != observed {
            return Err("Graph replay did not reproduce first output".into());
        }
        let input_spec = x
            .manifest
            .buffers
            .iter()
            .find(|b| b.name == x.manifest.validation.zero_input)
            .unwrap();
        let input = device_buffers[&input_spec.name];
        check(
            sys::cuMemsetD8Async(input, 0, input_spec.bytes()?, s.stream),
            "change actual input to zero",
        )?;
        check(
            sys::cuMemsetD8Async(output, 255, observed.len(), s.stream),
            "poison changed-input output",
        )?;
        check(sys::cuGraphLaunch(s.exec, s.stream), "replay changed input")?;
        check(
            sys::cuStreamSynchronize(s.stream),
            "changed-input synchronize",
        )?;
        check(
            sys::cuMemcpyDtoH_v2(observed.as_mut_ptr().cast(), output, observed.len()),
            "download changed-input output",
        )?;
        if floats(&observed, output_spec.dtype)
            .iter()
            .any(|v| *v != 0.0)
        {
            return Err("Graph did not compute zero output from changed input".into());
        }
        let original = &x.files[&input_spec.data.as_ref().unwrap().key()];
        check(
            sys::cuMemcpyHtoD_v2(input, original.as_ptr().cast(), original.len()),
            "restore actual input",
        )?;
        check(sys::cuCtxSynchronize(), "finish restored input transfer")?;
        check(
            sys::cuMemsetD8Async(output, 255, observed.len(), s.stream),
            "poison restored output",
        )?;
        check(
            sys::cuGraphLaunch(s.exec, s.stream),
            "replay restored input",
        )?;
        check(sys::cuStreamSynchronize(s.stream), "restore synchronize")?;
        check(
            sys::cuMemcpyDtoH_v2(observed.as_mut_ptr().cast(), output, observed.len()),
            "download restored output",
        )?;
        if observed != expected {
            return Err("Restored-input graph differs from first output".into());
        }
        let (mut begin, mut end) = (ptr::null_mut(), ptr::null_mut());
        check(sys::cuEventCreate(&mut begin, 0), "create begin event")?;
        s.events.push(begin);
        check(sys::cuEventCreate(&mut end, 0), "create end event")?;
        s.events.push(end);
        let mut times = vec![];
        for _ in 0..3 {
            check(sys::cuEventRecord(begin, s.stream), "record begin event")?;
            for _ in 0..x.manifest.validation.repetitions {
                check(sys::cuGraphLaunch(s.exec, s.stream), "timed graph replay")?
            }
            check(sys::cuEventRecord(end, s.stream), "record end event")?;
            check(sys::cuEventSynchronize(end), "synchronize end event")?;
            let mut ms = 0f32;
            check(
                sys::cuEventElapsedTime(&mut ms, begin, end),
                "elapsed events",
            )?;
            times.push(ms / x.manifest.validation.repetitions as f32);
        }
        times.sort_by(f32::total_cmp);
        let report = RunReport {
            manifest_sha256: x.manifest_sha256,
            device: DeviceInfo::Cuda {
                name: name
                    .iter()
                    .take_while(|c| **c != 0)
                    .map(|c| char::from(*c))
                    .collect(),
                sm: [major, minor],
                driver_version: s.driver.version,
                total_bytes: total,
            },
            buffer_bytes: x.buffer_bytes,
            artifact_validation_s: x.validation_s,
            device_load_s: load_s,
            first_launch_wall_s,
            graph_capture_s,
            hot_graph_cuda_event_ms: times[1],
            relative_l2,
            max_abs_error,
            changed_input_replay_verified: true,
            output_poisoning_replay_verified: true,
            output_elements: reference.len(),
            repetitions: x.manifest.validation.repetitions,
            scope: "Fixed-shape real projection AOT fixture; not a model loader, model TPS or concurrent state validation",
        };
        s.cleanup()?;
        Ok(report)
    }
}

pub(crate) mod executor;
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fp16_conversion_handles_subnormal_and_special_values() {
        assert_eq!(half_to_float(0x3c00), 1.0);
        assert_eq!(half_to_float(0xbc00), -1.0);
        assert_eq!(half_to_float(1), 2f32.powi(-24));
        assert_eq!(half_to_float(0x0400), 2f32.powi(-14));
        assert!(half_to_float(0x7c00).is_infinite());
        assert!(half_to_float(0x7e00).is_nan());
        assert!(half_to_float(0x8000).is_sign_negative());
    }
    #[test]
    fn bf16_conversion_preserves_bits_and_special_values() {
        for bits in [
            0u16, 1, 0x0080, 0x3f80, 0xbf80, 0x7f80, 0xff80, 0x7fc1, 0x8000,
        ] {
            let output = floats(&bits.to_le_bytes(), Dtype::Bf16);
            assert_eq!(output[0].to_bits(), u32::from(bits) << 16);
        }
    }
    #[test]
    fn rejects_nonfinite_numerical_validation() {
        assert!(errors(&[f32::NAN], &[1.0]).is_err());
        assert_eq!(errors(&[1.0, 2.0], &[1.0, 2.0]).unwrap(), (0.0, 0.0));
    }
    #[test]
    fn l2_persistence_window_caps_set_aside_and_computes_hit_ratio() {
        // Orin SM87: 2,883,584 B max persisting L2 -> cap at half (1,441,792 B).
        let max_p = 2_883_584;
        let max_w = 134_217_728;
        assert_eq!(l2_persistence_window(0, max_p, max_w), None);
        assert_eq!(l2_persistence_window(65536, 0, max_w), None);
        assert_eq!(l2_persistence_window(65536, max_p, 0), None);
        assert_eq!(
            l2_persistence_window(512 * 1024, max_p, max_w),
            Some((512 * 1024, 512 * 1024, 1.0))
        );
        let (p, w, ratio) = l2_persistence_window(4 * 1024 * 1024, max_p, max_w).unwrap();
        assert_eq!(p, max_p / 2);
        assert_eq!(w, 4 * 1024 * 1024);
        assert!((ratio - (p as f32 / w as f32)).abs() < 1e-6);
    }
    #[test]
    #[ignore = "requires exclusive GPU experiment lock"]
    fn l2_persistence_window_and_graph_capture_work_on_sm87() {
        let mut s = Session::new(Driver::load().unwrap());
        let mut base = 0u64;
        let bytes = 512 * 1024usize;
        // SAFETY: Session retains context, stream, buffer, and graph for synchronized cleanup.
        unsafe {
            check(sys::cuInit(0), "l2 test init").unwrap();
            check(sys::cuDeviceGet(&mut s.device, 0), "l2 test device").unwrap();
            check(sys::cuCtxGetCurrent(&mut s.previous), "l2 test previous").unwrap();
            let mut context = ptr::null_mut();
            check(
                sys::cuDevicePrimaryCtxRetain(&mut context, s.device),
                "l2 test context",
            )
            .unwrap();
            s.retained = true;
            check(sys::cuCtxSetCurrent(context), "l2 test current").unwrap();
            check(sys::cuStreamCreate(&mut s.stream, 1), "l2 test stream").unwrap();
            check(sys::cuMemAlloc_v2(&mut base, bytes), "l2 test alloc").unwrap();
            s.buffers.push(base);
        }
        s.configure_l2_persistence(base, bytes).unwrap();
        assert!(s.l2_persisting);
        // Verify stream with L2 persistence window cleanly captures & replays a CUDA Graph.
        // SAFETY: Session owns the live stream, allocation, and captured graph handles.
        unsafe {
            check(
                sys::cuStreamBeginCapture_v2(
                    s.stream,
                    sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                ),
                "l2 test begin capture",
            )
            .unwrap();
            s.capturing = true;
            check(
                sys::cuMemsetD8Async(base, 0x5a, bytes, s.stream),
                "l2 test memset in graph",
            )
            .unwrap();
            let code = sys::cuStreamEndCapture(s.stream, &mut s.graph);
            s.capturing = false;
            check(code, "l2 test end capture").unwrap();
            check(
                sys::cuGraphInstantiateWithFlags(&mut s.exec, s.graph, 0),
                "l2 test instantiate",
            )
            .unwrap();
            check(sys::cuGraphLaunch(s.exec, s.stream), "l2 test replay").unwrap();
            check(sys::cuStreamSynchronize(s.stream), "l2 test sync").unwrap();
            let mut out = vec![0u8; 64];
            check(
                sys::cuMemcpyDtoH_v2(out.as_mut_ptr().cast(), base, out.len()),
                "l2 test readback",
            )
            .unwrap();
            assert!(out.iter().all(|&b| b == 0x5a));
        }
        s.cleanup().unwrap();
        assert!(!s.l2_persisting);
    }
}
