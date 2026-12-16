//! Optional runtime-loaded NVIDIA Jetson Orin hardware JPEG decoder (`NVJPG`).
//!
//! Dynamically loads `/usr/lib/aarch64-linux-gnu/nvidia/libnvjpeg.so` and
//! `libnvbufsurface.so` via `dlopen` on `aarch64-linux` with zero compile-time
//! Tegra dependencies. Decodes large Baseline (`SOF0`) 3-channel YCbCr JPEGs on
//! Orin's dual `NVJPG0`/`NVJPG1` engines directly to pitch-linear YUV planes,
//! then converts full-range JFIF BT.601 YCbCr to `RGB8` using AArch64 NEON with
//! libjpeg-matching 9:3:3:1 fancy 4:2:0 chroma upsampling—completely avoiding
//! VIC's limited-range BT.601 mis-tagging bug. Unsupported bitstreams, tiny
//! images, corrupt streams, and non-Jetson platforms transparently fall back to
//! the pure-Rust `image` decoder.

#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
pub(super) fn try_decode_rgb(_data: &[u8], _max_side: u32) -> Option<image::RgbImage> {
    None
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
pub(super) use tegra::try_decode_rgb;

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
mod tegra {
    use image::RgbImage;
    use libc::{RTLD_LAZY, RTLD_LOCAL, c_char, c_int, c_uchar, c_uint, c_ulong, c_void};
    use rayon::prelude::*;
    use std::sync::{
        Mutex, OnceLock,
        atomic::{AtomicUsize, Ordering},
    };

    // Verified against L4T R36.4.3 `/usr/src/jetson_multimedia_api/include/libjpeg-8b/jpeglib.h`
    // and `nvbufsurface.h`. `jpeg_CreateDecompress` itself verifies both version and struct size.
    const JPEG_LIB_VERSION: c_int = 80;
    const DECOMPRESS_STRUCT_SIZE: usize = 776;
    const ERROR_MGR_SIZE: usize = 168;
    const NVBUF_SURFACE_SIZE: usize = 64;
    const DSTATE_READY: c_int = 202;
    const JCS_YCBCR: c_int = 3;
    const NVBUF_MAP_READ: c_int = 0;
    const DCTSIZE: c_uint = 8;

    // Offsets inside `jpeg_decompress_struct` (L4T libjpeg-8b TEGRA_ACCELERATE).
    const OFF_ERR: usize = 0;
    const OFF_MJPEG_DECODE: usize = 48;
    const OFF_IS_VENDORBUF: usize = 92;
    const OFF_P_VENDOR_BUF: usize = 96;
    const OFF_GLOBAL_STATE: usize = 108;
    const OFF_FD: usize = 112;
    const OFF_IMAGE_WIDTH: usize = 128;
    const OFF_IMAGE_HEIGHT: usize = 132;
    const OFF_NUM_COMPONENTS: usize = 136;
    const OFF_OUT_COLOR_SPACE: usize = 144;
    const OFF_COMP_INFO: usize = 384;
    const OFF_PROGRESSIVE_MODE: usize = 396;

    // Offsets inside `jpeg_error_mgr`.
    const OFF_ERROR_EXIT: usize = 0;
    const OFF_OUTPUT_MESSAGE: usize = 16;

    // Offsets inside `jpeg_component_info`.
    const OFF_V_SAMP_FACTOR: usize = 12;

    // Offsets inside `NvBufSurface` / `NvBufSurfaceParams`.
    const OFF_SURF_LIST: usize = 24;
    const OFF_PARAMS_PLANE_PARAMS: usize = 48;
    const OFF_PARAMS_MAPPED_ADDR: usize = 280;
    const OFF_PLANE_NUM_PLANES: usize = 0;
    const OFF_PLANE_PITCH: usize = 36;
    const OFF_MAPPED_ADDR: usize = 0;

    // Only offload medium/large JPEGs where HW decode beats CPU zune-jpeg decisively.
    const MIN_HW_PIXELS: usize = 512 * 512;
    const MAX_HW_PIXELS: usize = 16_777_216;
    const POOL_SLOTS: usize = 2;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Subsampling {
        Yuv420,
        Yuv422,
        Yuv444,
    }

    #[derive(Clone, Copy)]
    struct JpegProbe {
        width: u32,
        height: u32,
        subsampling: Subsampling,
    }

    /// Parse JPEG markers in pure Rust to admit only standard 8-bit Baseline (`SOF0`)
    /// 3-channel YCbCr images with complete `SOS` + `EOI` framing.
    fn probe_baseline_ycbcr(data: &[u8], max_side: u32) -> Option<JpegProbe> {
        if data.len() < 32 || data[0] != 0xFF || data[1] != 0xD8 {
            return None;
        }
        // Require an EOI marker near the end so truncated streams go to the Rust decoder.
        let tail_start = data.len().saturating_sub(64);
        if !data[tail_start..].windows(2).any(|w| w == [0xFF, 0xD9]) {
            return None;
        }

        let mut i = 2usize;
        let mut sof0: Option<JpegProbe> = None;
        while i + 1 < data.len() {
            if data[i] != 0xFF {
                return None;
            }
            while i < data.len() && data[i] == 0xFF {
                i += 1;
            }
            if i >= data.len() {
                return None;
            }
            let marker = data[i];
            i += 1;
            match marker {
                0x00 | 0x01 | 0xD0..=0xD8 => continue,
                0xD9 => return None,
                0xDA => {
                    // SOS: require single 3-component interleaved scan (non-progressive).
                    if i + 2 > data.len() {
                        return None;
                    }
                    let seg_len = u16::from_be_bytes([data[i], data[i + 1]]) as usize;
                    if seg_len < 6 || i + seg_len > data.len() {
                        return None;
                    }
                    let ns = data[i + 2];
                    if ns != 3 {
                        return None;
                    }
                    return sof0;
                }
                _ => {
                    if i + 2 > data.len() {
                        return None;
                    }
                    let seg_len = u16::from_be_bytes([data[i], data[i + 1]]) as usize;
                    if seg_len < 2 || i + seg_len > data.len() {
                        return None;
                    }
                    let payload = &data[i + 2..i + seg_len];
                    match marker {
                        0xC0 => {
                            if sof0.is_some() || payload.len() < 15 {
                                return None;
                            }
                            let precision = payload[0];
                            let height = u16::from_be_bytes([payload[1], payload[2]]) as u32;
                            let width = u16::from_be_bytes([payload[3], payload[4]]) as u32;
                            let components = payload[5];
                            if precision != 8
                                || components != 3
                                || width < 64
                                || height < 64
                                || width > max_side
                                || height > max_side
                            {
                                return None;
                            }
                            let pixels = (width as usize).checked_mul(height as usize)?;
                            if !(MIN_HW_PIXELS..=MAX_HW_PIXELS).contains(&pixels) {
                                return None;
                            }
                            let (h0, v0) = (payload[7] >> 4, payload[7] & 0x0F);
                            let (h1, v1) = (payload[10] >> 4, payload[10] & 0x0F);
                            let (h2, v2) = (payload[13] >> 4, payload[13] & 0x0F);
                            if (h1, v1) != (1, 1) || (h2, v2) != (1, 1) {
                                return None;
                            }
                            let subsampling = match (h0, v0) {
                                (2, 2) => Subsampling::Yuv420,
                                (2, 1) => Subsampling::Yuv422,
                                (1, 1) => Subsampling::Yuv444,
                                _ => return None,
                            };
                            sof0 = Some(JpegProbe {
                                width,
                                height,
                                subsampling,
                            });
                        }
                        // Reject progressive, extended, lossless, and arithmetic SOF markers.
                        0xC1..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => return None,
                        // Reject Adobe APP14 RGB/YCCK color transforms (only accept YCbCr = 1).
                        0xEE if payload.len() >= 12
                            && &payload[..5] == b"Adobe"
                            && payload[11] != 1 =>
                        {
                            return None;
                        }
                        _ => {}
                    }
                    i += seg_len;
                }
            }
        }
        None
    }

    type FnCreateDecompress = unsafe extern "C" fn(*mut c_void, c_int, usize);
    type FnDestroyDecompress = unsafe extern "C" fn(*mut c_void);
    type FnAbortDecompress = unsafe extern "C" fn(*mut c_void);
    type FnStdError = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
    type FnMemSrc = unsafe extern "C" fn(*mut c_void, *const c_uchar, c_ulong);
    type FnReadHeader = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
    type FnStartDecompress = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnReadRawData = unsafe extern "C" fn(*mut c_void, *mut c_void, c_uint) -> c_uint;
    type FnFinishDecompress = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnSurfFromFd = unsafe extern "C" fn(c_int, *mut *mut c_void) -> c_int;
    type FnSurfMap = unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int) -> c_int;
    type FnSurfSyncForCpu = unsafe extern "C" fn(*mut c_void, c_int, c_int) -> c_int;
    type FnSurfUnMap = unsafe extern "C" fn(*mut c_void, c_int, c_int) -> c_int;
    type FnSigSetJmp = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
    type FnSigLongJmp = unsafe extern "C" fn(*mut c_void, c_int) -> !;

    struct NvJpegLib {
        create_decompress: FnCreateDecompress,
        destroy_decompress: FnDestroyDecompress,
        abort_decompress: FnAbortDecompress,
        std_error: FnStdError,
        mem_src: FnMemSrc,
        read_header: FnReadHeader,
        start_decompress: FnStartDecompress,
        read_raw_data: FnReadRawData,
        finish_decompress: FnFinishDecompress,
        surf_from_fd: FnSurfFromFd,
        surf_map: FnSurfMap,
        surf_sync_for_cpu: FnSurfSyncForCpu,
        surf_unmap: FnSurfUnMap,
        sigsetjmp: FnSigSetJmp,
        siglongjmp: FnSigLongJmp,
    }

    // SAFETY: Function pointers loaded from process-lifetime shared libraries are immutable and Send+Sync.
    unsafe impl Send for NvJpegLib {}
    // SAFETY: Function pointers loaded from process-lifetime shared libraries are immutable and Send+Sync.
    unsafe impl Sync for NvJpegLib {}

    #[repr(C, align(16))]
    struct NvJpegErrMgr {
        pub_mgr: [u8; ERROR_MGR_SIZE],
        jmp_buf: [u128; 24],
        siglongjmp: Option<FnSigLongJmp>,
    }

    unsafe extern "C" fn silent_output_message(_cinfo: *mut c_void) {}

    unsafe extern "C" fn nvjpeg_error_exit(cinfo: *mut c_void) {
        // SAFETY: `cinfo` points to `jpeg_decompress_struct` whose offset 0 is our `NvJpegErrMgr`.
        unsafe {
            let err_ptr = *(cinfo.add(OFF_ERR) as *const *mut NvJpegErrMgr);
            let mgr = &mut *err_ptr;
            if let Some(longjmp) = mgr.siglongjmp {
                longjmp(mgr.jmp_buf.as_mut_ptr().cast::<c_void>(), 1);
            }
            std::process::abort();
        }
    }

    #[inline(never)]
    unsafe fn call_guarded_c(
        jmp_buf: *mut c_void,
        sigsetjmp_fn: FnSigSetJmp,
        inner_fn: unsafe extern "C" fn(*mut c_void) -> c_int,
        arg: *mut c_void,
    ) -> c_int {
        let ret: usize;
        // SAFETY: Saves callee-saved x19/x20 with 16-byte stack alignment, calls glibc
        // `__sigsetjmp(jmp_buf, 0)`, then executes `inner_fn(arg)` which uses only C-ABI FFI calls
        // with zero Rust Drop values. Any `siglongjmp` from `nvjpeg_error_exit` lands after `blr`,
        // restores x19/x20/sp, and returns `-1`.
        unsafe {
            core::arch::asm!(
                "stp x19, x20, [sp, #-16]!",
                "mov x19, x2",
                "mov x20, x3",
                "mov x2, x1",
                "mov w1, #0",
                "blr x2",
                "cbnz w0, 2f",
                "mov x0, x20",
                "blr x19",
                "b 3f",
                "2:",
                "mov w0, #-1",
                "3:",
                "ldp x19, x20, [sp], #16",
                inout("x0") jmp_buf => ret,
                in("x1") sigsetjmp_fn,
                in("x2") inner_fn,
                in("x3") arg,
                clobber_abi("C"),
            );
        }
        ret as c_int
    }

    unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &std::ffi::CStr) -> Option<T> {
        // SAFETY: `name` is a valid CStr and `handle` is a valid dlopen handle or RTLD_DEFAULT.
        let ptr = unsafe { libc::dlsym(handle, name.as_ptr().cast::<c_char>()) };
        if ptr.is_null() {
            return None;
        }
        // SAFETY: Caller passes the exact C function-pointer type matching the resolved symbol.
        Some(unsafe { std::mem::transmute_copy(&ptr) })
    }

    fn load_lib() -> Option<&'static NvJpegLib> {
        static LIB: OnceLock<Option<NvJpegLib>> = OnceLock::new();
        LIB.get_or_init(|| {
            if std::env::var_os("ORINFER_DISABLE_NVJPG").is_some_and(|v| v != "0" && !v.is_empty())
            {
                return None;
            }
            // SAFETY: `dlopen` with valid NUL-terminated absolute library paths on aarch64-linux.
            let jpeg_h = unsafe {
                libc::dlopen(
                    c"/usr/lib/aarch64-linux-gnu/nvidia/libnvjpeg.so"
                        .as_ptr()
                        .cast::<c_char>(),
                    RTLD_LAZY | RTLD_LOCAL,
                )
            };
            if jpeg_h.is_null() {
                return None;
            }
            // SAFETY: `dlopen` for Tegra NvBufSurface library.
            let mut surf_h = unsafe {
                libc::dlopen(
                    c"/usr/lib/aarch64-linux-gnu/nvidia/libnvbufsurface.so.1.0.0"
                        .as_ptr()
                        .cast::<c_char>(),
                    RTLD_LAZY | RTLD_LOCAL,
                )
            };
            if surf_h.is_null() {
                // SAFETY: Fallback unversioned soname.
                surf_h = unsafe {
                    libc::dlopen(
                        c"/usr/lib/aarch64-linux-gnu/nvidia/libnvbufsurface.so"
                            .as_ptr()
                            .cast::<c_char>(),
                        RTLD_LAZY | RTLD_LOCAL,
                    )
                };
            }
            if surf_h.is_null() {
                return None;
            }
            // SAFETY: Resolve exact C ABI symbols from loaded Tegra libraries and glibc.
            unsafe {
                Some(NvJpegLib {
                    create_decompress: load_sym(jpeg_h, c"jpeg_CreateDecompress")?,
                    destroy_decompress: load_sym(jpeg_h, c"jpeg_destroy_decompress")?,
                    abort_decompress: load_sym(jpeg_h, c"jpeg_abort_decompress")?,
                    std_error: load_sym(jpeg_h, c"jpeg_std_error")?,
                    mem_src: load_sym(jpeg_h, c"jpeg_mem_src")?,
                    read_header: load_sym(jpeg_h, c"jpeg_read_header")?,
                    start_decompress: load_sym(jpeg_h, c"jpeg_start_decompress")?,
                    read_raw_data: load_sym(jpeg_h, c"jpeg_read_raw_data")?,
                    finish_decompress: load_sym(jpeg_h, c"jpeg_finish_decompress")?,
                    surf_from_fd: load_sym(surf_h, c"NvBufSurfaceFromFd")?,
                    surf_map: load_sym(surf_h, c"NvBufSurfaceMap")?,
                    surf_sync_for_cpu: load_sym(surf_h, c"NvBufSurfaceSyncForCpu")?,
                    surf_unmap: load_sym(surf_h, c"NvBufSurfaceUnMap")?,
                    sigsetjmp: load_sym(libc::RTLD_DEFAULT, c"__sigsetjmp")?,
                    siglongjmp: load_sym(libc::RTLD_DEFAULT, c"siglongjmp")?,
                })
            }
        })
        .as_ref()
    }

    struct NvJpegSlot {
        lib: &'static NvJpegLib,
        cinfo: Box<[u8; DECOMPRESS_STRUCT_SIZE]>,
        jerr: Box<NvJpegErrMgr>,
        initialized: bool,
    }

    // SAFETY: Each `NvJpegSlot` is exclusively owned behind a `Mutex` and never accessed concurrently.
    unsafe impl Send for NvJpegSlot {}

    impl Drop for NvJpegSlot {
        fn drop(&mut self) {
            if self.initialized {
                // SAFETY: `cinfo` was initialized by `jpeg_CreateDecompress`.
                unsafe {
                    (self.lib.destroy_decompress)(self.cinfo.as_mut_ptr().cast::<c_void>());
                }
            }
        }
    }

    #[repr(C)]
    struct CreateArgs {
        lib: *const NvJpegLib,
        cinfo: *mut c_void,
    }

    unsafe extern "C" fn create_inner(arg: *mut c_void) -> c_int {
        // SAFETY: Pure C FFI initialization with no Rust Drop objects.
        unsafe {
            let a = &*(arg as *const CreateArgs);
            let lib = &*a.lib;
            (lib.create_decompress)(a.cinfo, JPEG_LIB_VERSION, DECOMPRESS_STRUCT_SIZE);
            0
        }
    }

    #[repr(C)]
    struct DecodeArgs {
        lib: *const NvJpegLib,
        cinfo: *mut c_void,
        data: *const u8,
        len: usize,
        surface_scratch: *mut c_void,
        out_fd: c_int,
        out_w: u32,
        out_h: u32,
    }

    unsafe extern "C" fn decode_inner(arg: *mut c_void) -> c_int {
        // SAFETY: Pure C FFI sequence with zero Rust Drop values; any libjpeg error triggers
        // `siglongjmp` back to `call_guarded_c`.
        unsafe {
            let a = &mut *(arg as *mut DecodeArgs);
            let lib = &*a.lib;
            let c = a.cinfo as *mut u8;

            *(c.add(OFF_OUT_COLOR_SPACE) as *mut c_int) = JCS_YCBCR;
            (lib.mem_src)(a.cinfo, a.data, a.len as c_ulong);
            *(c.add(OFF_OUT_COLOR_SPACE) as *mut c_int) = JCS_YCBCR;
            (lib.read_header)(a.cinfo, 1);

            let progressive = *(c.add(OFF_PROGRESSIVE_MODE) as *const c_int);
            let num_comp = *(c.add(OFF_NUM_COMPONENTS) as *const c_int);
            let comp_info = *(c.add(OFF_COMP_INFO) as *const *const u8);
            if progressive != 0 || num_comp != 3 || comp_info.is_null() {
                (lib.abort_decompress)(a.cinfo);
                return -2;
            }
            let v_samp = *(comp_info.add(OFF_V_SAMP_FACTOR) as *const c_int);
            if !(1..=2).contains(&v_samp) {
                (lib.abort_decompress)(a.cinfo);
                return -2;
            }

            *(c.add(OFF_OUT_COLOR_SPACE) as *mut c_int) = JCS_YCBCR;
            *(c.add(OFF_IS_VENDORBUF) as *mut c_int) = 1;
            *(c.add(OFF_P_VENDOR_BUF) as *mut *mut c_void) = a.surface_scratch;

            (lib.start_decompress)(a.cinfo);
            let state = *(c.add(OFF_GLOBAL_STATE) as *const c_int);
            if state != DSTATE_READY {
                (lib.abort_decompress)(a.cinfo);
                return -3;
            }
            (lib.read_raw_data)(a.cinfo, std::ptr::null_mut(), (v_samp as c_uint) * DCTSIZE);
            (lib.finish_decompress)(a.cinfo);

            a.out_w = *(c.add(OFF_IMAGE_WIDTH) as *const c_uint);
            a.out_h = *(c.add(OFF_IMAGE_HEIGHT) as *const c_uint);
            a.out_fd = *(c.add(OFF_FD) as *const c_int);
            0
        }
    }

    impl NvJpegSlot {
        fn new(lib: &'static NvJpegLib) -> Option<Self> {
            let mut cinfo = Box::new([0u8; DECOMPRESS_STRUCT_SIZE]);
            let mut jerr = Box::new(NvJpegErrMgr {
                pub_mgr: [0u8; ERROR_MGR_SIZE],
                jmp_buf: [0u128; 24],
                siglongjmp: Some(lib.siglongjmp),
            });
            // SAFETY: Initialize `jpeg_error_mgr`, override `error_exit` and `output_message`,
            // then call `jpeg_CreateDecompress` guarded by `call_guarded_c`.
            unsafe {
                let err_ptr = (lib.std_error)(jerr.pub_mgr.as_mut_ptr().cast::<c_void>());
                *(jerr.pub_mgr.as_mut_ptr().add(OFF_ERROR_EXIT)
                    as *mut unsafe extern "C" fn(*mut c_void)) = nvjpeg_error_exit;
                *(jerr.pub_mgr.as_mut_ptr().add(OFF_OUTPUT_MESSAGE)
                    as *mut unsafe extern "C" fn(*mut c_void)) = silent_output_message;
                *(cinfo.as_mut_ptr().add(OFF_ERR) as *mut *mut c_void) = err_ptr;

                let mut args = CreateArgs {
                    lib,
                    cinfo: cinfo.as_mut_ptr().cast::<c_void>(),
                };
                let rc = call_guarded_c(
                    jerr.jmp_buf.as_mut_ptr().cast::<c_void>(),
                    lib.sigsetjmp,
                    create_inner,
                    (&mut args as *mut CreateArgs).cast::<c_void>(),
                );
                if rc != 0 {
                    return None;
                }
                // `mjpeg_decode = FALSE` uses single-shot BlockType 256 without BlockType 277's
                // ~55 ms resolution-switch teardown penalty. Each decode creates and destroys a
                // fresh `NvJpegSlot` because L4T R36.4.3 BlockType 256 silently returns stale
                // dmabuf contents when reusing `cinfo` across consecutive same-resolution JPEGs.
                *(cinfo.as_mut_ptr().add(OFF_MJPEG_DECODE) as *mut c_int) = 0;
            }
            Some(Self {
                lib,
                cinfo,
                jerr,
                initialized: true,
            })
        }

        fn decode(&mut self, data: &[u8], probe: JpegProbe) -> Option<RgbImage> {
            let mut surface_scratch = [0u8; NVBUF_SURFACE_SIZE];
            let mut args = DecodeArgs {
                lib: self.lib,
                cinfo: self.cinfo.as_mut_ptr().cast::<c_void>(),
                data: data.as_ptr(),
                len: data.len(),
                surface_scratch: surface_scratch.as_mut_ptr().cast::<c_void>(),
                out_fd: -1,
                out_w: 0,
                out_h: 0,
            };
            // SAFETY: Guarded C FFI decode into Tegra NVJPG dmabuf.
            let rc = unsafe {
                call_guarded_c(
                    self.jerr.jmp_buf.as_mut_ptr().cast::<c_void>(),
                    self.lib.sigsetjmp,
                    decode_inner,
                    (&mut args as *mut DecodeArgs).cast::<c_void>(),
                )
            };
            if rc != 0 || args.out_fd < 0 || args.out_w != probe.width || args.out_h != probe.height
            {
                return None;
            }

            let mut surf_ptr: *mut c_void = std::ptr::null_mut();
            // SAFETY: `args.out_fd` is the live Tegra dmabuf owned by `self.cinfo` until next decode.
            let from_rc = unsafe { (self.lib.surf_from_fd)(args.out_fd, &mut surf_ptr) };
            if from_rc != 0 || surf_ptr.is_null() {
                return None;
            }
            // SAFETY: Map all planes for CPU read and invalidate caches before reading.
            let map_rc = unsafe { (self.lib.surf_map)(surf_ptr, 0, -1, NVBUF_MAP_READ) };
            if map_rc != 0 {
                return None;
            }
            // SAFETY: Invalidate CPU caches for the mapped Tegra dmabuf planes before reading.
            let sync_rc = unsafe { (self.lib.surf_sync_for_cpu)(surf_ptr, 0, -1) };
            let result = if sync_rc == 0 {
                // SAFETY: `surf_ptr` is mapped and CPU-synced; offsets verified against L4T R36.4.3 headers.
                unsafe { extract_rgb_from_nvbuf(surf_ptr, probe) }
            } else {
                None
            };
            // SAFETY: Always unmap the surface before returning.
            unsafe {
                (self.lib.surf_unmap)(surf_ptr, 0, -1);
            }
            result
        }
    }

    unsafe fn extract_rgb_from_nvbuf(
        surf_ptr: *const c_void,
        probe: JpegProbe,
    ) -> Option<RgbImage> {
        // SAFETY: Caller guarantees `surf_ptr` is a valid CPU-mapped `NvBufSurface`.
        let (y_ptr, u_ptr, v_ptr, y_pitch, u_pitch, v_pitch) = unsafe {
            let base = surf_ptr as *const u8;
            let list = *(base.add(OFF_SURF_LIST) as *const *const u8);
            if list.is_null() {
                return None;
            }
            let plane_params = list.add(OFF_PARAMS_PLANE_PARAMS);
            let num_planes = *(plane_params.add(OFF_PLANE_NUM_PLANES) as *const u32);
            if num_planes < 3 {
                return None;
            }
            let pitches = plane_params.add(OFF_PLANE_PITCH) as *const u32;
            let mapped = list.add(OFF_PARAMS_MAPPED_ADDR).add(OFF_MAPPED_ADDR) as *const *const u8;
            let yp = *pitches as usize;
            let up = *pitches.add(1) as usize;
            let vp = *pitches.add(2) as usize;
            let y0 = *mapped;
            let u0 = *mapped.add(1);
            let v0 = *mapped.add(2);
            if y0.is_null() || u0.is_null() || v0.is_null() {
                return None;
            }
            (y0, u0, v0, yp, up, vp)
        };

        let w = probe.width as usize;
        let h = probe.height as usize;
        let (cw, ch) = match probe.subsampling {
            Subsampling::Yuv420 => (w.div_ceil(2), h.div_ceil(2)),
            Subsampling::Yuv422 => (w.div_ceil(2), h),
            Subsampling::Yuv444 => (w, h),
        };
        if y_pitch < w || u_pitch < cw || v_pitch < cw {
            return None;
        }
        // SAFETY: `NvBufSurface` guarantees at least `height * pitch` readable bytes per plane.
        let (y_plane, u_plane, v_plane) = unsafe {
            (
                std::slice::from_raw_parts(y_ptr, h * y_pitch),
                std::slice::from_raw_parts(u_ptr, ch * u_pitch),
                std::slice::from_raw_parts(v_ptr, ch * v_pitch),
            )
        };

        let mut rgb = vec![0u8; w * h * 3];
        match probe.subsampling {
            Subsampling::Yuv420 => {
                yuv420_fancy_to_rgb8(
                    y_plane, y_pitch, u_plane, u_pitch, v_plane, v_pitch, w, h, &mut rgb,
                );
            }
            Subsampling::Yuv422 => {
                yuv422_fancy_to_rgb8(
                    y_plane, y_pitch, u_plane, u_pitch, v_plane, v_pitch, w, h, &mut rgb,
                );
            }
            Subsampling::Yuv444 => {
                yuv444_to_rgb8(
                    y_plane, y_pitch, u_plane, u_pitch, v_plane, v_pitch, w, h, &mut rgb,
                );
            }
        }
        RgbImage::from_raw(probe.width, probe.height, rgb)
    }

    #[inline]
    fn ycbcr_pixel_to_rgb(y: u8, cb_u8: u8, cr_u8: u8) -> [u8; 3] {
        let yv = i32::from(y);
        let cb = i32::from(cb_u8) - 128;
        let cr = i32::from(cr_u8) - 128;
        let r = (yv + ((91_881 * cr + 32_768) >> 16)).clamp(0, 255) as u8;
        let g = (yv - ((22_554 * cb + 46_802 * cr + 32_768) >> 16)).clamp(0, 255) as u8;
        let b = (yv + ((116_130 * cb + 32_768) >> 16)).clamp(0, 255) as u8;
        [r, g, b]
    }

    /// Convert 8 full-range BT.601 Y/Cb/Cr pixels to interleaved `RGB8` using AArch64 NEON.
    #[inline]
    unsafe fn ycbcr8_to_rgb8_neon(
        y8: std::arch::aarch64::uint8x8_t,
        u8v: std::arch::aarch64::uint8x8_t,
        v8v: std::arch::aarch64::uint8x8_t,
        dst: *mut u8,
    ) {
        use std::arch::aarch64::*;
        // SAFETY: Caller guarantees `dst` has 24 writable bytes. Q14 fixed-point BT.601 full-range
        // coefficients match JFIF YCbCr->RGB within <0.01 LSB.
        unsafe {
            let c128 = vdupq_n_s16(128);
            let y16 = vreinterpretq_s16_u16(vmovl_u8(y8));
            let cb16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(u8v)), c128);
            let cr16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(v8v)), c128);

            let y_lo = vshll_n_s16::<14>(vget_low_s16(y16));
            let y_hi = vshll_n_s16::<14>(vget_high_s16(y16));
            let cb_lo = vget_low_s16(cb16);
            let cb_hi = vget_high_s16(cb16);
            let cr_lo = vget_low_s16(cr16);
            let cr_hi = vget_high_s16(cr16);

            let r_lo = vmlal_n_s16(y_lo, cr_lo, 22_970);
            let r_hi = vmlal_n_s16(y_hi, cr_hi, 22_970);

            let g_lo = vmlal_n_s16(vmlal_n_s16(y_lo, cb_lo, -5_638), cr_lo, -11_700);
            let g_hi = vmlal_n_s16(vmlal_n_s16(y_hi, cb_hi, -5_638), cr_hi, -11_700);

            let b_lo = vmlal_n_s16(y_lo, cb_lo, 29_032);
            let b_hi = vmlal_n_s16(y_hi, cb_hi, 29_032);

            let r16 = vcombine_s16(vrshrn_n_s32::<14>(r_lo), vrshrn_n_s32::<14>(r_hi));
            let g16 = vcombine_s16(vrshrn_n_s32::<14>(g_lo), vrshrn_n_s32::<14>(g_hi));
            let b16 = vcombine_s16(vrshrn_n_s32::<14>(b_lo), vrshrn_n_s32::<14>(b_hi));

            let rgb = uint8x8x3_t(vqmovun_s16(r16), vqmovun_s16(g16), vqmovun_s16(b16));
            vst3_u8(dst, rgb);
        }
    }

    /// Standard libjpeg 9:3:3:1 fancy 4:2:0 chroma upsampling + full-range BT.601 YCbCr->RGB8.
    #[allow(clippy::too_many_arguments)]
    fn yuv420_fancy_to_rgb8(
        y_plane: &[u8],
        y_pitch: usize,
        u_plane: &[u8],
        u_pitch: usize,
        v_plane: &[u8],
        v_pitch: usize,
        w: usize,
        h: usize,
        rgb: &mut [u8],
    ) {
        use std::arch::aarch64::*;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let row_stride = w * 3;
        rgb.par_chunks_exact_mut(row_stride)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let y_row = &y_plane[y * y_pitch..y * y_pitch + w];
                let cy0 = y >> 1;
                let cy1 = if (y & 1) != 0 {
                    (cy0 + 1).min(ch - 1)
                } else {
                    cy0.saturating_sub(1)
                };
                let u0 = &u_plane[cy0 * u_pitch..cy0 * u_pitch + cw];
                let u1 = &u_plane[cy1 * u_pitch..cy1 * u_pitch + cw];
                let v0 = &v_plane[cy0 * v_pitch..cy0 * v_pitch + cw];
                let v1 = &v_plane[cy1 * v_pitch..cy1 * v_pitch + cw];

                // Left boundary pixel x = 0 (and x = 1 if w >= 2) handled cleanly in scalar.
                let mut x = 0usize;
                let scalar_end = w.min(2);
                while x < scalar_end {
                    let cx0 = x >> 1;
                    let cx1 = if (x & 1) != 0 {
                        (cx0 + 1).min(cw - 1)
                    } else {
                        cx0.saturating_sub(1)
                    };
                    let u = ((9 * u32::from(u0[cx0])
                        + 3 * u32::from(u0[cx1])
                        + 3 * u32::from(u1[cx0])
                        + u32::from(u1[cx1])
                        + 8)
                        >> 4) as u8;
                    let v = ((9 * u32::from(v0[cx0])
                        + 3 * u32::from(v0[cx1])
                        + 3 * u32::from(v1[cx0])
                        + u32::from(v1[cx1])
                        + 8)
                        >> 4) as u8;
                    let px = ycbcr_pixel_to_rgb(y_row[x], u, v);
                    dst_row[x * 3..x * 3 + 3].copy_from_slice(&px);
                    x += 1;
                }

                // Interior NEON loop: 16 luma pixels (8 chroma pairs) per iteration using
                // both halves of the 8-wide 9:3:3:1 chroma upsample (`vzip1_u8` + `vzip2_u8`).
                while x + 16 <= w && (x >> 1) + 9 <= cw {
                    let cx = x >> 1;
                    // SAFETY: `cx >= 1` and `cx + 9 <= cw`, so `cx - 1..cx + 9` has 8 valid bytes
                    // at offsets `cx - 1`, `cx`, `cx + 1`, and `dst_row` has 48 writable bytes.
                    unsafe {
                        let y_lo = vld1_u8(y_row.as_ptr().add(x));
                        let y_hi = vld1_u8(y_row.as_ptr().add(x + 8));
                        let upsample_8_to_16 = |r0: &[u8], r1: &[u8]| -> (uint8x8_t, uint8x8_t) {
                            let c0_prev = vmovl_u8(vld1_u8(r0.as_ptr().add(cx - 1)));
                            let c0_cur = vmovl_u8(vld1_u8(r0.as_ptr().add(cx)));
                            let c0_next = vmovl_u8(vld1_u8(r0.as_ptr().add(cx + 1)));
                            let c1_prev = vmovl_u8(vld1_u8(r1.as_ptr().add(cx - 1)));
                            let c1_cur = vmovl_u8(vld1_u8(r1.as_ptr().add(cx)));
                            let c1_next = vmovl_u8(vld1_u8(r1.as_ptr().add(cx + 1)));

                            let three = vdupq_n_u16(3);
                            let v_prev = vmlaq_u16(c1_prev, c0_prev, three);
                            let v_cur = vmlaq_u16(c1_cur, c0_cur, three);
                            let v_next = vmlaq_u16(c1_next, c0_next, three);

                            let even = vrshrn_n_u16::<4>(vmlaq_u16(v_prev, v_cur, three));
                            let odd = vrshrn_n_u16::<4>(vmlaq_u16(v_next, v_cur, three));
                            (vzip1_u8(even, odd), vzip2_u8(even, odd))
                        };
                        let (u_lo, u_hi) = upsample_8_to_16(u0, u1);
                        let (v_lo, v_hi) = upsample_8_to_16(v0, v1);
                        ycbcr8_to_rgb8_neon(y_lo, u_lo, v_lo, dst_row.as_mut_ptr().add(x * 3));
                        ycbcr8_to_rgb8_neon(
                            y_hi,
                            u_hi,
                            v_hi,
                            dst_row.as_mut_ptr().add((x + 8) * 3),
                        );
                    }
                    x += 16;
                }

                while x < w {
                    let cx0 = x >> 1;
                    let cx1 = if (x & 1) != 0 {
                        (cx0 + 1).min(cw - 1)
                    } else {
                        cx0.saturating_sub(1)
                    };
                    let u = ((9 * u32::from(u0[cx0])
                        + 3 * u32::from(u0[cx1])
                        + 3 * u32::from(u1[cx0])
                        + u32::from(u1[cx1])
                        + 8)
                        >> 4) as u8;
                    let v = ((9 * u32::from(v0[cx0])
                        + 3 * u32::from(v0[cx1])
                        + 3 * u32::from(v1[cx0])
                        + u32::from(v1[cx1])
                        + 8)
                        >> 4) as u8;
                    let px = ycbcr_pixel_to_rgb(y_row[x], u, v);
                    dst_row[x * 3..x * 3 + 3].copy_from_slice(&px);
                    x += 1;
                }
            });
    }

    #[allow(clippy::too_many_arguments)]
    fn yuv422_fancy_to_rgb8(
        y_plane: &[u8],
        y_pitch: usize,
        u_plane: &[u8],
        u_pitch: usize,
        v_plane: &[u8],
        v_pitch: usize,
        w: usize,
        _h: usize,
        rgb: &mut [u8],
    ) {
        let cw = w.div_ceil(2);
        let row_stride = w * 3;
        rgb.par_chunks_exact_mut(row_stride)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let y_row = &y_plane[y * y_pitch..y * y_pitch + w];
                let u_row = &u_plane[y * u_pitch..y * u_pitch + cw];
                let v_row = &v_plane[y * v_pitch..y * v_pitch + cw];
                for x in 0..w {
                    let cx0 = x >> 1;
                    let cx1 = if (x & 1) != 0 {
                        (cx0 + 1).min(cw - 1)
                    } else {
                        cx0.saturating_sub(1)
                    };
                    let u = ((3 * u32::from(u_row[cx0]) + u32::from(u_row[cx1]) + 2) >> 2) as u8;
                    let v = ((3 * u32::from(v_row[cx0]) + u32::from(v_row[cx1]) + 2) >> 2) as u8;
                    let px = ycbcr_pixel_to_rgb(y_row[x], u, v);
                    dst_row[x * 3..x * 3 + 3].copy_from_slice(&px);
                }
            });
    }

    #[allow(clippy::too_many_arguments)]
    fn yuv444_to_rgb8(
        y_plane: &[u8],
        y_pitch: usize,
        u_plane: &[u8],
        u_pitch: usize,
        v_plane: &[u8],
        v_pitch: usize,
        w: usize,
        _h: usize,
        rgb: &mut [u8],
    ) {
        use std::arch::aarch64::*;
        let row_stride = w * 3;
        rgb.par_chunks_exact_mut(row_stride)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let y_row = &y_plane[y * y_pitch..y * y_pitch + w];
                let u_row = &u_plane[y * u_pitch..y * u_pitch + w];
                let v_row = &v_plane[y * v_pitch..y * v_pitch + w];
                let mut x = 0usize;
                while x + 8 <= w {
                    // SAFETY: `x + 8 <= w`, so all three planes have 8 readable bytes and `dst_row` has 24 writable bytes.
                    unsafe {
                        let y8 = vld1_u8(y_row.as_ptr().add(x));
                        let u8v = vld1_u8(u_row.as_ptr().add(x));
                        let v8v = vld1_u8(v_row.as_ptr().add(x));
                        ycbcr8_to_rgb8_neon(y8, u8v, v8v, dst_row.as_mut_ptr().add(x * 3));
                    }
                    x += 8;
                }
                while x < w {
                    let px = ycbcr_pixel_to_rgb(y_row[x], u_row[x], v_row[x]);
                    dst_row[x * 3..x * 3 + 3].copy_from_slice(&px);
                    x += 1;
                }
            });
    }

    struct DecoderPool {
        lib: &'static NvJpegLib,
        slots: [Mutex<()>; POOL_SLOTS],
        next: AtomicUsize,
    }

    fn pool() -> Option<&'static DecoderPool> {
        let lib = load_lib()?;
        static POOL: OnceLock<Option<DecoderPool>> = OnceLock::new();
        POOL.get_or_init(|| {
            // Smoke-check that Tegra NVJPG session creation works on this host.
            let _probe_slot = NvJpegSlot::new(lib)?;
            Some(DecoderPool {
                lib,
                slots: [Mutex::new(()), Mutex::new(())],
                next: AtomicUsize::new(0),
            })
        })
        .as_ref()
    }

    /// Attempt hardware Baseline JPEG decode on Orin's dual `NVJPG` engines.
    /// Returns `None` for any unsupported image, tiny image, error, or non-Jetson host.
    pub(in crate::server::image) fn try_decode_rgb(data: &[u8], max_side: u32) -> Option<RgbImage> {
        let probe = probe_baseline_ycbcr(data, max_side)?;
        let pool = pool()?;
        let start = pool.next.fetch_add(1, Ordering::Relaxed) % POOL_SLOTS;
        // Prefer an uncontended slot so two concurrent images hit NVJPG0 + NVJPG1 simultaneously.
        let _guard = (0..POOL_SLOTS)
            .find_map(|offset| pool.slots[(start + offset) % POOL_SLOTS].try_lock().ok())
            .unwrap_or_else(|| pool.slots[start].lock().unwrap_or_else(|e| e.into_inner()));
        let mut slot = NvJpegSlot::new(pool.lib)?;
        slot.decode(data, probe)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use image::{ImageFormat, ImageReader};
        use std::io::Cursor;

        fn make_jpeg(w: u32, h: u32, seed: u32) -> Vec<u8> {
            let img = RgbImage::from_fn(w, h, |x, y| {
                let r = (((x * (3 + seed) + y * (5 + seed) + seed * 41) % 256) as u8)
                    .saturating_add(if x % 64 < 4 { 40 } else { 0 });
                let g = ((x * (7 + seed) + y * (2 + seed) + seed * 73) % 256) as u8;
                let b = (((x + seed * 19) ^ (y * (3 + seed))) % 256) as u8;
                image::Rgb([r, g, b])
            });
            let mut buf = Cursor::new(Vec::new());
            image::DynamicImage::ImageRgb8(img)
                .write_to(&mut buf, ImageFormat::Jpeg)
                .unwrap();
            buf.into_inner()
        }

        fn assert_matches_software(label: &str, jpg: &[u8]) {
            let hw = try_decode_rgb(jpg, 32768).expect("NVJPG decode on Orin");
            let sw = ImageReader::new(Cursor::new(jpg))
                .with_guessed_format()
                .unwrap()
                .decode()
                .unwrap()
                .to_rgb8();
            assert_eq!(hw.dimensions(), sw.dimensions(), "{label}");
            let mut sum = 0u64;
            let mut max_d = 0i32;
            for (&a, &b) in hw.as_raw().iter().zip(sw.as_raw()) {
                let d = (i32::from(a) - i32::from(b)).abs();
                sum += d as u64;
                max_d = max_d.max(d);
            }
            let mae = sum as f64 / hw.as_raw().len() as f64;
            assert!(
                mae < 0.5 && max_d <= 6,
                "{label}: mae={mae:.4} max_d={max_d}"
            );
        }

        #[test]
        fn nvjpg_matches_software_jpeg_and_recovers_from_corrupt_scan() {
            // Even when running on non-Tegra aarch64 CI, `load_lib()` cleanly returns None.
            if load_lib().is_none() {
                return;
            }
            for (w, h) in [(768, 512), (1025, 641)] {
                let jpg = make_jpeg(w, h, 0);
                assert_matches_software(&format!("{w}x{h}"), &jpg);
            }

            // Regression: consecutive distinct JPEGs of identical dimensions must never return
            // stale dmabuf contents across either NVJPG pool slot.
            for (w, h) in [(512, 512), (768, 512)] {
                let first = make_jpeg(w, h, 1);
                let second = make_jpeg(w, h, 7);
                for (step, jpg) in [&first, &first, &second, &second, &first, &second]
                    .into_iter()
                    .enumerate()
                {
                    assert_matches_software(&format!("{w}x{h} step={step}"), jpg);
                }
            }

            // Corrupt the entropy scan payload while keeping valid SOI/SOF0/SOS/EOI framing,
            // ensuring the `sigsetjmp` guard catches libjpeg errors without aborting and leaves
            // the decoder slot healthy for subsequent images.
            let mut corrupt = make_jpeg(768, 512, 2);
            let mid = corrupt.len() / 2;
            for b in &mut corrupt[mid..mid + 128] {
                *b = 0xFF;
            }
            let _ = try_decode_rgb(&corrupt, 32768);
            let valid = make_jpeg(768, 512, 3);
            assert_matches_software("post-corrupt 768x512", &valid);

            // Verify concurrent dual-engine decode across both NVJPG pool slots.
            let a = make_jpeg(768, 512, 4);
            let b = make_jpeg(1025, 641, 5);
            let (ra, rb) = rayon::join(
                || try_decode_rgb(&a, 32768).expect("slot A"),
                || try_decode_rgb(&b, 32768).expect("slot B"),
            );
            assert_eq!(ra.dimensions(), (768, 512));
            assert_eq!(rb.dimensions(), (1025, 641));
        }
    }
}
