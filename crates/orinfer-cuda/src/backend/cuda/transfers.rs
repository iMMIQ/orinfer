//! Bounded host storage for stream-ordered inputs and small control readbacks.
//! Caller-owned slices can be released immediately after an upload is queued.
use super::{Result, check, ptr, sys};
use crate::backend::transfers::{UploadOps, UploadRing};
use std::ffi::c_void;

pub(super) const UPLOAD_BYTES: usize = 1024 << 10;
const UPLOAD_SLOTS: usize = 24;
pub(super) const READBACK_BYTES: usize = 4096;

struct CudaUploadOps {
    stream: sys::CUstream,
}

impl UploadOps<*mut c_void, sys::CUevent> for CudaUploadOps {
    fn alloc_slab(&mut self, bytes: usize) -> Result<*mut c_void> {
        let mut pointer = ptr::null_mut();
        // SAFETY: Current session owns this allocation until synchronized cleanup.
        unsafe {
            check(
                sys::cuMemHostAlloc(&mut pointer, bytes, 0),
                "allocate input staging",
            )?;
        }
        Ok(pointer)
    }
    fn create_event(&mut self) -> Result<sys::CUevent> {
        let mut event = ptr::null_mut();
        // SAFETY: The newly registered slot owns the timing-disabled event.
        unsafe {
            check(
                sys::cuEventCreate(&mut event, 2),
                "allocate input completion",
            )?;
        }
        Ok(event)
    }
    fn record_event(&mut self, event: &sys::CUevent) -> Result<()> {
        // SAFETY: The event covers all queued reads from this live slab.
        unsafe {
            check(
                sys::cuEventRecord(*event, self.stream),
                "seal input staging",
            )
        }
    }
    fn wait_event(&mut self, event: &sys::CUevent) -> Result<()> {
        // SAFETY: A slot is overwritten only after its preceding DMA completed.
        unsafe { check(sys::cuEventSynchronize(*event), "reuse input staging") }
    }
    fn sync_stream(&mut self) -> Result<()> {
        // SAFETY: Recover stronger stream dependency on prior failed event record.
        unsafe {
            check(
                sys::cuStreamSynchronize(self.stream),
                "recover input staging",
            )
        }
    }
    fn stage_and_copy(
        &mut self,
        slab: &mut *mut c_void,
        slab_offset: usize,
        destination: u64,
        bytes: &[u8],
    ) -> Result<()> {
        // SAFETY: UploadRing guarantees `slab_offset + bytes.len() <= UPLOAD_BYTES`
        // and prior DMA completion before reusing the slab.
        unsafe {
            let source = slab.add(slab_offset);
            ptr::copy_nonoverlapping(bytes.as_ptr(), source.cast(), bytes.len());
            check(
                sys::cuMemcpyHtoDAsync_v2(destination, source, bytes.len(), self.stream),
                "enqueue model input",
            )
        }
    }
}

pub(super) struct Transfers {
    uploads: UploadRing<*mut c_void, sys::CUevent>,
    readback: *mut c_void,
    readback_pending: bool,
    readback_capacity: usize,
}
impl Default for Transfers {
    fn default() -> Self {
        Self {
            uploads: UploadRing::new(UPLOAD_BYTES, UPLOAD_SLOTS),
            readback: ptr::null_mut(),
            readback_pending: false,
            readback_capacity: 0,
        }
    }
}
impl Transfers {
    pub(super) fn upload(
        &mut self,
        stream: sys::CUstream,
        destination: u64,
        bytes: &[u8],
    ) -> Result<()> {
        let mut ops = CudaUploadOps { stream };
        self.uploads.upload(&mut ops, destination, bytes)
    }
    #[cfg(test)]
    fn upload_chunk(
        &mut self,
        stream: sys::CUstream,
        destination: u64,
        bytes: &[u8],
    ) -> Result<()> {
        let mut ops = CudaUploadOps { stream };
        self.uploads.upload_chunk(&mut ops, destination, bytes)
    }

    /// Each region is copied into the next contiguous part of the host output.
    pub(super) fn readback(
        &mut self,
        stream: sys::CUstream,
        regions: &[(u64, usize)],
        output: &mut [u8],
    ) -> Result<()> {
        self.readback_with_limit(stream, regions, output, READBACK_BYTES)
    }
    pub(super) fn bulk_readback(
        &mut self,
        stream: sys::CUstream,
        regions: &[(u64, usize)],
        output: &mut [u8],
    ) -> Result<()> {
        self.readback_with_limit(stream, regions, output, 4 << 20)
    }
    fn readback_with_limit(
        &mut self,
        stream: sys::CUstream,
        regions: &[(u64, usize)],
        output: &mut [u8],
        limit: usize,
    ) -> Result<()> {
        let bytes = regions.iter().try_fold(0usize, |sum, (_, n)| {
            sum.checked_add(*n).ok_or("Control readback size overflow")
        })?;
        if bytes != output.len() || bytes > limit {
            return Err("Control readback exceeds pinned buffer".into());
        }
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: This buffer remains session-owned even if a queued copy fails.
        // Copies and producer kernels share the explicit stream; only their final
        // dependency must complete before the caller can inspect the controls.
        unsafe {
            if self.readback_pending {
                check(sys::cuStreamSynchronize(stream), "recover control readback")?;
            }
            if self.readback_capacity < bytes && !self.readback.is_null() {
                check(
                    sys::cuMemFreeHost(self.readback),
                    "resize KV readback staging",
                )?;
                self.readback = ptr::null_mut();
                self.readback_capacity = 0;
            }
            if self.readback.is_null() {
                check(
                    sys::cuMemHostAlloc(&mut self.readback, limit, 0),
                    "allocate control readback",
                )?;
                self.readback_capacity = limit;
            }
            self.readback_pending = true;
            let mut offset = 0;
            for &(source, size) in regions {
                check(
                    sys::cuMemcpyDtoHAsync_v2(self.readback.add(offset), source, size, stream),
                    "enqueue model controls",
                )?;
                offset += size;
            }
            check(sys::cuStreamSynchronize(stream), "wait for model controls")?;
            self.readback_pending = false;
            ptr::copy_nonoverlapping(self.readback.cast(), output.as_mut_ptr(), bytes);
        }
        Ok(())
    }

    /// The owning session must first synchronize its stream successfully.
    pub(super) fn release(&mut self) -> Vec<(sys::CUresult, &'static str)> {
        let mut results = Vec::new();
        // SAFETY: Called only by session cleanup after all DMA has completed.
        unsafe {
            for slot in self.uploads.drain() {
                if let Some(event) = slot.event
                    && !event.is_null()
                {
                    results.push((sys::cuEventDestroy_v2(event), "destroy input event"));
                }
                results.push((sys::cuMemFreeHost(slot.slab), "free input staging"));
            }
            if !self.readback.is_null() {
                results.push((sys::cuMemFreeHost(self.readback), "free control readback"));
                self.readback = ptr::null_mut();
            }
        }
        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cuda::{Driver, Session};

    #[test]
    fn invalid_transfer_extents_are_rejected_before_using_cuda() {
        let mut transfers = Transfers::default();
        assert!(
            transfers
                .upload_chunk(ptr::null_mut(), 0, &vec![0; UPLOAD_BYTES + 1])
                .is_err()
        );
        assert!(
            transfers
                .upload(ptr::null_mut(), u64::MAX, &[0; 2])
                .is_err()
        );
        assert!(
            transfers
                .readback(ptr::null_mut(), &[(0, 4)], &mut [0; 8])
                .is_err()
        );
        assert!(
            transfers
                .readback(
                    ptr::null_mut(),
                    &[(0, READBACK_BYTES + 1)],
                    &mut vec![0; READBACK_BYTES + 1]
                )
                .is_err()
        );
        transfers.upload(ptr::null_mut(), 0, &[]).unwrap();
        transfers.readback(ptr::null_mut(), &[], &mut []).unwrap();
        assert!(transfers.uploads.is_empty());
        assert!(transfers.readback.is_null());
    }

    #[test]
    #[ignore = "requires exclusive GPU experiment lock"]
    fn staged_inputs_outlive_callers_and_wrap_without_overwriting_dma() {
        let mut session = Session::new(Driver::load().unwrap());
        // SAFETY: This test owns the current context; every successful handle
        // and allocation immediately belongs to Session for synchronized cleanup.
        unsafe {
            check(sys::cuInit(0), "transfer test init").unwrap();
            check(
                sys::cuDeviceGet(&mut session.device, 0),
                "transfer test device",
            )
            .unwrap();
            check(
                sys::cuCtxGetCurrent(&mut session.previous),
                "transfer test previous",
            )
            .unwrap();
            let mut context = ptr::null_mut();
            check(
                sys::cuDevicePrimaryCtxRetain(&mut context, session.device),
                "transfer test context",
            )
            .unwrap();
            session.retained = true;
            check(sys::cuCtxSetCurrent(context), "transfer test current").unwrap();
            check(
                sys::cuStreamCreate(&mut session.stream, 1),
                "transfer test stream",
            )
            .unwrap();
        }
        let iterations = UPLOAD_SLOTS * 3;
        let bytes = iterations * UPLOAD_BYTES;
        let mut allocation = 0;
        // SAFETY: Session retains both source/destination halves until all work completes.
        unsafe {
            check(
                sys::cuMemAlloc_v2(&mut allocation, bytes * 2),
                "transfer test allocation",
            )
            .unwrap();
        }
        session.buffers.push(allocation);
        for i in 0..iterations {
            let size = if i % 3 == 0 { UPLOAD_BYTES } else { 4 };
            let mut data = vec![i as u8; size];
            let offset = i * UPLOAD_BYTES;
            session
                .transfers
                .borrow_mut()
                .upload(session.stream, allocation + offset as u64, &data)
                .unwrap();
            data.fill(255);
            // SAFETY: Both ranges are session-owned and disjoint; the copy is
            // queued after its upload and before the source slot can be reused.
            unsafe {
                check(
                    sys::cuMemcpyDtoDAsync_v2(
                        allocation + (bytes + offset) as u64,
                        allocation + offset as u64,
                        size,
                        session.stream,
                    ),
                    "transfer test dependent copy",
                )
                .unwrap();
            }
        }
        let regions: Vec<_> = (0..iterations)
            .map(|i| (allocation + (bytes + i * UPLOAD_BYTES) as u64, 4))
            .collect();
        let mut result = vec![0; iterations * 4];
        session
            .transfers
            .borrow_mut()
            .readback(session.stream, &regions, &mut result)
            .unwrap();
        for (i, value) in result.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(value, &[i as u8; 4]);
        }
        for i in (0..iterations).step_by(3) {
            let mut tail = [0; 4];
            session
                .transfers
                .borrow_mut()
                .readback(
                    session.stream,
                    &[(allocation + (bytes + (i + 1) * UPLOAD_BYTES - 4) as u64, 4)],
                    &mut tail,
                )
                .unwrap();
            assert_eq!(tail, [i as u8; 4]);
        }
        let mut large = vec![91; UPLOAD_BYTES * 3 + 17];
        session
            .transfers
            .borrow_mut()
            .upload(session.stream, allocation, &large)
            .unwrap();
        large.fill(255);
        let mut ends = [0; 8];
        session
            .transfers
            .borrow_mut()
            .readback(
                session.stream,
                &[(allocation, 4), (allocation + (large.len() - 4) as u64, 4)],
                &mut ends,
            )
            .unwrap();
        assert_eq!(ends, [91; 8]);
        session.cleanup().unwrap();
        assert!(session.transfers.borrow().uploads.is_empty());
        assert!(session.transfers.borrow().readback.is_null());
    }
}
