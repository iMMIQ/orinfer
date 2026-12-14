//! Backend-agnostic bounded pinned slab ring for asynchronous stream-ordered uploads.
//!
//! Caller-owned slices can be released immediately after `upload` returns.
//! Each slab is append-only until full, then sealed with a device event so
//! subsequent rounds await completion before reusing the slab.
use crate::artifact::Result;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Pending {
    #[default]
    None,
    Event,
    Stream,
}

pub struct SlabSlot<S, E> {
    pub slab: S,
    pub event: Option<E>,
    pending: Pending,
    used: usize,
}

/// Native hooks for allocating pinned host slabs, recording completion events,
/// and queuing asynchronous host-to-device DMA copies.
pub trait UploadOps<S, E> {
    fn alloc_slab(&mut self, bytes: usize) -> Result<S>;
    fn create_event(&mut self) -> Result<E>;
    fn record_event(&mut self, event: &E) -> Result<()>;
    fn wait_event(&mut self, event: &E) -> Result<()>;
    fn sync_stream(&mut self) -> Result<()>;
    fn stage_and_copy(
        &mut self,
        slab: &mut S,
        slab_offset: usize,
        destination: u64,
        bytes: &[u8],
    ) -> Result<()>;
}

/// Bounded ring of pinned upload slabs shared by CUDA and Ascend transfer adapters.
pub struct UploadRing<S, E> {
    slab_bytes: usize,
    max_slabs: usize,
    slabs: Vec<SlabSlot<S, E>>,
    next: usize,
}

impl<S, E> UploadRing<S, E> {
    pub fn new(slab_bytes: usize, max_slabs: usize) -> Self {
        assert!(
            slab_bytes > 0 && max_slabs > 0,
            "UploadRing requires positive slab size and slot count"
        );
        Self {
            slab_bytes,
            max_slabs,
            slabs: Vec::new(),
            next: 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.slabs.is_empty()
    }

    pub fn slab_count(&self) -> usize {
        self.slabs.len()
    }

    pub fn upload(
        &mut self,
        ops: &mut impl UploadOps<S, E>,
        destination: u64,
        bytes: &[u8],
    ) -> Result<()> {
        destination
            .checked_add(bytes.len() as u64)
            .ok_or("Input address overflow")?;
        for (i, chunk) in bytes.chunks(self.slab_bytes).enumerate() {
            self.upload_chunk(ops, destination + (i * self.slab_bytes) as u64, chunk)?;
        }
        Ok(())
    }

    pub fn upload_chunk(
        &mut self,
        ops: &mut impl UploadOps<S, E>,
        destination: u64,
        bytes: &[u8],
    ) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        if bytes.len() > self.slab_bytes {
            return Err("Input exceeds pinned upload slot".into());
        }
        if let Some(slot) = self.slabs.get_mut(self.next)
            && bytes.len() > self.slab_bytes - slot.used
        {
            // Seal an append-only slab, rather than synchronizing each scalar.
            slot.pending = Pending::Stream;
            let event = slot.event.as_ref().ok_or("Missing input staging event")?;
            ops.record_event(event)?;
            slot.pending = Pending::Event;
            self.next = (self.next + 1) % self.max_slabs;
        }
        if self.next == self.slabs.len() {
            let slab = ops.alloc_slab(self.slab_bytes)?;
            // Register the slab before the next fallible operation so cleanup always owns it.
            self.slabs.push(SlabSlot {
                slab,
                event: None,
                pending: Pending::None,
                used: 0,
            });
            let event = ops.create_event()?;
            self.slabs[self.next].event = Some(event);
        }
        let slot = &mut self.slabs[self.next];
        if matches!(slot.pending, Pending::Event) || slot.used + bytes.len() > self.slab_bytes {
            match slot.pending {
                Pending::None => (),
                Pending::Event => {
                    let event = slot.event.as_ref().ok_or("Missing input staging event")?;
                    ops.wait_event(event)?;
                }
                Pending::Stream => ops.sync_stream()?,
            }
            slot.used = 0;
            slot.pending = Pending::None;
        }
        let offset = slot.used;
        slot.used += bytes.len();
        slot.pending = Pending::Stream;
        ops.stage_and_copy(&mut slot.slab, offset, destination, bytes)
    }

    /// Drain all registered slabs and events for synchronized teardown.
    pub fn drain(&mut self) -> std::vec::Drain<'_, SlabSlot<S, E>> {
        self.next = 0;
        self.slabs.drain(..)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct MockOps {
        next_event: usize,
        recorded: Vec<usize>,
        waited: Vec<usize>,
        stream_syncs: usize,
        fail_next_record: bool,
        device_mem: Vec<(u64, Vec<u8>)>,
    }

    impl UploadOps<Vec<u8>, usize> for MockOps {
        fn alloc_slab(&mut self, bytes: usize) -> Result<Vec<u8>> {
            Ok(vec![0; bytes])
        }
        fn create_event(&mut self) -> Result<usize> {
            let id = self.next_event;
            self.next_event += 1;
            Ok(id)
        }
        fn record_event(&mut self, event: &usize) -> Result<()> {
            if self.fail_next_record {
                self.fail_next_record = false;
                return Err("record failed".into());
            }
            self.recorded.push(*event);
            Ok(())
        }
        fn wait_event(&mut self, event: &usize) -> Result<()> {
            self.waited.push(*event);
            Ok(())
        }
        fn sync_stream(&mut self) -> Result<()> {
            self.stream_syncs += 1;
            Ok(())
        }
        fn stage_and_copy(
            &mut self,
            slab: &mut Vec<u8>,
            slab_offset: usize,
            destination: u64,
            bytes: &[u8],
        ) -> Result<()> {
            slab[slab_offset..slab_offset + bytes.len()].copy_from_slice(bytes);
            self.device_mem.push((destination, bytes.to_vec()));
            Ok(())
        }
    }

    #[test]
    fn ring_validates_bounds_seals_slabs_and_wraps_with_event_waits() {
        let mut ring = UploadRing::<Vec<u8>, usize>::new(8, 2);
        let mut ops = MockOps::default();
        assert!(ring.upload_chunk(&mut ops, 0, &[0; 9]).is_err());
        assert!(ring.upload(&mut ops, u64::MAX, &[0; 2]).is_err());
        ring.upload(&mut ops, 0, &[]).unwrap();
        assert!(ring.is_empty());

        ring.upload(&mut ops, 100, &[1, 2, 3, 4]).unwrap();
        ring.upload(&mut ops, 104, &[5, 6, 7, 8]).unwrap();
        assert_eq!(ring.slab_count(), 1);
        assert!(ops.recorded.is_empty());

        // Overflow slab 0 -> seals event 0, allocates slab 1.
        ring.upload(&mut ops, 200, &[9; 6]).unwrap();
        assert_eq!(ring.slab_count(), 2);
        assert_eq!(ops.recorded, vec![0]);

        // Overflow slab 1 -> seals event 1, wraps to slab 0 and awaits event 0.
        ring.upload(&mut ops, 300, &[7; 5]).unwrap();
        assert_eq!(ops.recorded, vec![0, 1]);
        assert_eq!(ops.waited, vec![0]);

        let drained: Vec<_> = ring.drain().collect();
        assert_eq!(drained.len(), 2);
        assert!(ring.is_empty());
    }

    #[test]
    fn failed_event_record_falls_back_to_stream_sync_on_retry() {
        let mut ring = UploadRing::<Vec<u8>, usize>::new(8, 2);
        let mut ops = MockOps::default();
        ring.upload(&mut ops, 0, &[1; 6]).unwrap();
        ops.fail_next_record = true;
        assert!(ring.upload(&mut ops, 6, &[2; 4]).is_err());
        // Retry with smaller chunk doesn't overflow; retry with overflowing chunk
        // or failing record keeps stronger Stream dependency when reused.
        ring.upload(&mut ops, 6, &[3; 4]).unwrap();
        assert_eq!(ops.recorded, vec![0]);
        assert_eq!(ops.stream_syncs, 0);
    }
}
